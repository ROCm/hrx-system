# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exercise the public executable and operator flow without a GPU or weights."""

import http.client
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote, urlsplit

from loom_serve_testing.http_harness import control, running_server, wait_status
from loom_serve_testing.logs import LogClient

SERVER = Path(sys.argv.pop(1)).resolve()
PACKAGE = Path(sys.argv.pop(1)).resolve().parent
FORMAT = Path(sys.argv.pop(1)).resolve()


class ServerTest(unittest.TestCase):
    def test_listener_grants_follow_the_accepted_connection(self):
        grants = (
            "management",
            "telemetry",
            "infer",
            "conversation+management",
            "conversation+management+telemetry",
        )
        with tempfile.TemporaryDirectory() as temporary:
            with running_server(
                [
                    str(SERVER),
                    "--device=task",
                    "--pool_backing=fixed",
                    "--workers=1",
                    *(f"--listen={grant}@127.0.0.1:0" for grant in grants),
                ],
                Path(temporary) / "listeners.log",
            ) as (_, bound):
                first = urlsplit(f"http://{bound}")
                listeners = control(first, "GET", "/v1/status", 200)["server"][
                    "resources"
                ]["listeners"]
                operator, monitor, engine, editors, workstation = [
                    urlsplit("http://" + item["address"]) for item in listeners
                ]
                for client, pages in (
                    (operator, ["management"]),
                    (monitor, ["telemetry"]),
                    (engine, []),
                    (editors, ["conversation", "management"]),
                    (workstation, ["conversation", "management", "telemetry"]),
                ):
                    capabilities = control(client, "GET", "/v1/dashboard", 200)
                    self.assertEqual(
                        [page for page, enabled in capabilities.items() if enabled],
                        pages,
                    )

                body = {
                    "name": "vectors",
                    "admission": "drained",
                    "base_directory": str(PACKAGE),
                    "definition": json.loads((PACKAGE / "model.json").read_text())[
                        "definition"
                    ],
                }
                self.post(monitor, "/v1/models/register", body, expected=403)
                self.post(engine, "/v1/models/register", body, expected=403)
                self.post(operator, "/v1/models/register", body, expected=202)
                selector = {"model": "vectors"}
                self.post(monitor, "/v1/models/undrain", selector, expected=403)
                self.post(engine, "/v1/models/undrain", selector, expected=403)
                for client in (monitor, engine):
                    control(client, "GET", "/v1/config", 403)

                def confirm(action, revision, expected):
                    control(
                        operator,
                        "POST",
                        "/v1/models/" + action,
                        expected,
                        headers={"X-Loom-If-Admission": revision},
                        body=json.dumps(selector),
                    )

                original = control(operator, "GET", "/v1/status", 200)["data"][0]
                revision = original["loom"]["admission_revision"]
                confirm("undrain", revision, 200)
                confirm("drain", revision, 412)
                wait_status(operator, model="vectors", phase="idle")
                query = {**selector, "input": ["a"], "dimensions": 2}
                for client in (operator, monitor):
                    self.post(client, "/v1/embeddings", query, expected=403)
                    control(client, "DELETE", "/v1/checkpoints/example", 403)
                result = self.post(engine, "/v1/embeddings", query)
                self.assertEqual(result["data"][0]["embedding"], [1, 1])
                for method, path in (
                    ("GET", "/v1/models/variants"),
                    ("GET", "/v1/requests"),
                    ("POST", "/v1/pools/trim"),
                ):
                    control(
                        monitor, method, path, 403, headers={"X-Loom-Model": "vectors"}
                    )
                for client, path, expected, location in (
                    (monitor, "/dashboard/", 302, "telemetry"),
                    (monitor, "/dashboard/telemetry", 200, None),
                    (monitor, "/dashboard/app.js", 200, None),
                    (monitor, "/dashboard/events.js", 200, None),
                    (monitor, "/dashboard/mcp-worker.js", 403, None),
                    (monitor, "/dashboard/conversation", 403, None),
                    (monitor, "/dashboard/chat.html?private", 403, None),
                    (monitor, "/dashboard/management.html", 403, None),
                    (operator, "/dashboard/", 302, "management"),
                    (
                        operator,
                        "/dashboard/management.html?x=%23",
                        302,
                        "management?x=%23",
                    ),
                    (operator, "/dashboard/management", 200, None),
                    (operator, "/dashboard/app.js", 200, None),
                    (operator, "/dashboard/events.js", 200, None),
                    (operator, "/dashboard/code.html", 403, None),
                    (operator, "/dashboard/telemetry", 403, None),
                    (operator, "/dashboard/index.html", 403, None),
                    (operator, "/dashboard/preview.html", 403, None),
                    (editors, "/dashboard", 302, "dashboard/conversation"),
                    (editors, "/dashboard/conversation", 200, None),
                    (workstation, "/", 302, "dashboard/telemetry"),
                    (engine, "/dashboard/", 403, None),
                    (engine, "/dashboard/telemetry", 403, None),
                    (engine, "/dashboard/app.js", 403, None),
                    (engine, "/dashboard/events.js", 403, None),
                ):
                    connection = http.client.HTTPConnection(
                        client.hostname, client.port
                    )
                    try:
                        connection.request(
                            "GET", path, headers={"Accept-Encoding": "gzip"}
                        )
                        response = connection.getresponse()
                        self.assertEqual(response.status, expected, path)
                        self.assertEqual(response.getheader("Location"), location, path)
                        response.read()
                    finally:
                        connection.close()

                # A removal confirmed before the model reopened and served
                # new work stays stale even after the model drains again.
                self.post(operator, "/v1/models/drain", selector)
                confirm("unregister", revision, 412)
                drained = control(operator, "GET", "/v1/status", 200)["data"][0]
                current = drained["loom"]["admission_revision"]
                # An idempotent drain preserves the current confirmation.
                confirm("drain", current, 200)
                confirm("unregister", current, 202)
                while control(operator, "GET", "/v1/status", 200)["data"]:
                    pass
                self.post(operator, "/v1/models/register", body, expected=202)
                # Both registrations start drained. The first confirmation
                # cannot apply to a new registration under the same name.
                for action in ("undrain", "unregister"):
                    confirm(action, revision, 412)
                replacement = control(operator, "GET", "/v1/status", 200)["data"][0]
                self.assertEqual(replacement["id"], selector["model"])
                self.assertEqual(replacement["loom"]["status"]["admission"], "drained")
                confirm("unregister", replacement["loom"]["admission_revision"], 202)
                self.assertEqual(
                    control(operator, "GET", "/v1/config", 200)["models"], []
                )

    def test_downloaded_catalog_restarts_from_read_only_files(self):
        launcher = [
            str(SERVER),
            "--device=task",
            "--pool_backing=fixed",
            "--workers=1",
            "--listen=conversation+management+telemetry@127.0.0.1:0",
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            downloads = root / "downloads"
            downloads.mkdir()
            assets = root / 'model "files"'
            shutil.copytree(PACKAGE, assets)
            # A differently named card exercises the direct --model/--preset path.
            card = assets / "release.json"
            (assets / "card.json").rename(card)
            shutil.copyfile(assets / "tokenizer.json", assets / "vocabulary.data")
            original = json.loads((assets / "model.json").read_text())
            startup = {**original, "name": "once", "base_directory": assets.name}
            (root / "startup.json").write_text(json.dumps(startup))
            saved = downloads / "models.json"
            with running_server(
                [
                    *launcher,
                    "--model=startup.json",
                    f"--model={card.relative_to(root)}",
                ],
                root / "first.log",
                cwd=root,
            ) as (_, bound):
                address = urlsplit("http://" + bound)
                first = control(address, "GET", "/v1/config", 200)
                startup_entry = next(m for m in first["models"] if m["name"] == "once")
                self.assertEqual(Path(startup_entry["base_directory"]), assets)
                absolute = dict(original["definition"])
                for key in ("prepare", "control", "assets"):
                    absolute[key] = str(assets / absolute[key])
                absolute["sources"] = [
                    str(assets / path) for path in absolute["sources"]
                ]
                independent = {"name": "absolute", "definition": absolute}
                self.post(address, "/v1/models/register", independent, expected=202)
                live = {
                    **original,
                    "name": "live//vectors",
                    "base_directory": str(assets),
                }
                live["definition"]["pending_requests"] = 7
                live["definition"]["options"] = {"batch_units": 23}
                # The deployment reader accepts JSONC. The download is strict JSON.
                request = json.dumps(live).replace(
                    '"batch_units": 23}', '"batch_units": 23, /* policy */}'
                )
                control(address, "POST", "/v1/models/register", 202, body=request)
                self.post(
                    address, "/v1/models/unregister", {"model": "once"}, expected=202
                )
                wait_status(address, model=live["name"], phase="idle")
                query = {"model": live["name"], "input": ["a", "bbb"], "dimensions": 2}
                expected = self.post(address, "/v1/embeddings", query)["data"]
                self.post(address, "/v1/models/drain", {"model": live["name"]})
                connection = http.client.HTTPConnection(address.hostname, address.port)
                try:
                    connection.request("GET", "/v1/config")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertIn("no-store", response.getheader("Cache-Control"))
                    self.assertIn(
                        'filename="loom-models.json"',
                        response.getheader("Content-Disposition"),
                    )
                    payload = response.read()
                    self.assertEqual(
                        int(response.getheader("Content-Length")), len(payload)
                    )
                    saved.write_bytes(payload)
                finally:
                    connection.close()
                catalog = json.loads(saved.read_bytes())
                self.assertEqual(set(catalog), {"schema_version", "models"})
                self.assertEqual(catalog["schema_version"], 1)
                entries = {x["name"]: x for x in catalog["models"]}
                self.assertEqual(
                    set(entries), {"loom-fixture/embedding", live["name"], "absolute"}
                )
                self.assertEqual(entries["absolute"], independent)
                self.assertEqual(entries[live["name"]], live)
                selected = entries["loom-fixture/embedding"]
                self.assertEqual(
                    selected["model"], {"path": "release.json", "preset": "check"}
                )
                self.assertEqual(Path(selected["base_directory"]), assets)

                # A memory-only package has no locator a fresh process could reopen.
                package = {**original, "name": "upload", "admission": "drained"}
                parts = [
                    "--part",
                    'Content-Disposition: form-data; name="request"',
                    "",
                    json.dumps(package),
                    "--part",
                    'Content-Disposition: form-data; name="file"; filename="local.loom"',
                    "",
                    "// source",
                    "--part--",
                    "",
                ]
                control(
                    address,
                    "POST",
                    "/v1/models/register",
                    202,
                    headers={"Content-Type": "multipart/form-data; boundary=part"},
                    body="\r\n".join(parts),
                )
                error = control(address, "GET", "/v1/config", 409)
                self.assertIn("upload", error["error"]["message"])

            saved.chmod(0o444)
            with running_server(
                [*launcher, "--model_catalog=models.json"],
                root / "second.log",
                cwd=downloads,
            ) as (_, bound):
                address = urlsplit("http://" + bound)
                for name in entries:
                    wait_status(address, model=name, phase="idle")
                    data = self.post(
                        address, "/v1/embeddings", {**query, "model": name}
                    )["data"]
                    self.assertEqual(data, expected)
                self.assertEqual(control(address, "GET", "/v1/config", 200), catalog)
            self.assertEqual(saved.read_bytes(), payload)

    def test_bad_catalog_fails_before_listening(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "models.json"
            for contents, error in (
                ('{"schema_version":2,"models":[]}', "schema_version"),
                ('{"schema_version":1,"models":[],"listen":"public"}', "unknown"),
                ('{"schema_version":1,"models":[],"models":[]}', "duplicate"),
                ('{"schema_version":1,"models":[{}]}', "models[0]"),
                ('{"schema_version":1,"models":[{},{}]}', "model_capacity"),
            ):
                with self.subTest(contents=contents):
                    path.write_text(contents)
                    result = subprocess.run(
                        [str(SERVER), "--model_capacity=1", f"--model_catalog={path}"],
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                    self.assertNotIn('"event":"ready"', result.stderr)

    def test_model_retrieval_tracks_the_published_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            name = "org/vectors+local%2F?rev#2"
            document = json.loads((PACKAGE / "model.json").read_text())
            startup = []
            for index, model_id in enumerate((name, "variants")):
                path = directory / f"{index}.json"
                path.write_text(
                    json.dumps(
                        {**document, "base_directory": str(PACKAGE), "name": model_id}
                    )
                )
                startup.append(f"--model={path}")
            with running_server(
                [
                    str(SERVER),
                    "--device=task",
                    "--pool_backing=fixed",
                    "--workers=1",
                    "--listen=127.0.0.1:0",
                    *startup,
                ],
                directory / "server.log",
            ) as (_, bound):
                address = urlsplit(f"http://{bound}")
                for model_id in (name, "variants"):
                    wait_status(address, model=model_id, phase="idle")
                # Client-wide query parameters accompany both discovery and inference.
                query = "?request_id=a%2Fb&next=/v1/status"
                catalog = control(address, "GET", "/v1/models" + query, 200)["data"]
                self.assertEqual({entry["id"] for entry in catalog}, {name, "variants"})
                for entry in catalog:
                    path = "/v1/models/" + quote(entry["id"], safe="+")
                    self.assertEqual(control(address, "GET", path + query, 200), entry)
                inferred = self.post(
                    address,
                    "/v1/embeddings" + query,
                    {"model": name, "input": ["a", "bbb"], "dimensions": 2},
                )
                self.assertEqual(
                    [row["embedding"] for row in inferred["data"]], [[1, 1], [6, 3]]
                )
                control(address, "GET", "/absent?next=/v1/models", 404)
                inventory = control(
                    address,
                    "GET",
                    "/v1/models/variants",
                    200,
                    headers={"X-Loom-Model": name},
                )
                self.assertEqual(inventory["model"], name)

                path = "/v1/models/" + quote(name, safe="")
                self.post(address, "/v1/models/drain", {"model": name})
                drained = {
                    entry["id"]: entry
                    for entry in control(address, "GET", "/v1/models", 200)["data"]
                }
                self.assertEqual(
                    control(
                        address,
                        "GET",
                        "/models/" + quote(name, safe="/+") + "?request_id=1",
                        200,
                    ),
                    drained[name],
                )
                self.post(
                    address, "/v1/models/unregister", {"model": name}, expected=202
                )
                missing = control(address, "GET", path, 404)["error"]
                self.assertEqual(missing["code"], "model_not_found")
                self.assertIn(name, missing["message"])
                missing = control(address, "GET", "/v1/models/caf%C3%A9", 404)["error"]
                self.assertEqual(missing["code"], "model_not_found")
                self.assertIn("café", missing["message"])
                for invalid in ("bad%2", "%gg", "%00", "%ff"):
                    control(address, "GET", "/v1/models/" + invalid, 400)

    def test_raw_tokenization_tracks_the_single_registered_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            document = json.loads((PACKAGE / "model.json").read_text())
            document["base_directory"] = str(PACKAGE)
            vocabulary = json.loads((PACKAGE / "tokenizer.json").read_text())
            vocabulary["model"]["vocab"].update(a=1, b=0)
            (directory / "tokenizer.json").write_text(json.dumps(vocabulary))
            other = {
                **document,
                "name": "other",
                "admission": "drained",
                "definition": {**document["definition"], "assets": str(directory)},
            }
            log = directory / "server.log"
            with running_server(
                [
                    str(SERVER),
                    "--device=task",
                    "--pool_backing=fixed",
                    "--workers=1",
                    "--listen=127.0.0.1:0",
                ],
                log,
            ) as (process, bound_address):
                self.assertIsNotNone(bound_address, log.read_text())
                address = urlsplit(f"http://{bound_address}")
                text = {"content": "ab"}
                empty = self.post(address, "/tokenize", text, expected=404)["error"]
                self.assertNotEqual(empty.get("code"), "model_not_found")
                self.post(address, "/v1/models/register", document, expected=202)
                tokens = self.post(address, "/tokenize?request_id=encode", text)
                self.assertEqual(tokens, {"tokens": [0, 1]})
                self.assertEqual(
                    self.post(address, "/detokenize?request_id=decode", tokens), text
                )
                self.post(address, "/tokenize", {**text, "model": ""}, expected=400)
                missing = self.post(
                    address, "/tokenize", {**text, "model": "absent"}, expected=404
                )["error"]
                self.assertEqual(missing["code"], "model_not_found")
                self.post(address, "/v1/embeddings", {"input": "ab"}, expected=400)
                self.post(address, "/v1/models/drain", {}, expected=400)

                # The vocabulary is ambiguous even while the peer is drained.
                self.post(address, "/v1/models/register", other, expected=202)
                for path, body in (("/tokenize", text), ("/detokenize", tokens)):
                    error = self.post(address, path, body, expected=400)["error"]
                    self.assertIn("/v1/models", error["message"])
                first = {"model": document["name"]}
                self.assertEqual(
                    self.post(address, "/tokenize", {**text, **first}), tokens
                )
                self.post(address, "/v1/models/undrain", {"model": "other"})
                self.assertEqual(
                    self.post(address, "/detokenize", {**tokens, "model": "other"}),
                    {"content": "ba"},
                )
                self.post(address, "/v1/models/unregister", first, expected=202)
                while len(control(address, "GET", "/v1/status", 200)["data"]) != 1:
                    pass
                tokens = self.post(address, "/tokenize", text)
                self.assertEqual(tokens, {"tokens": [1, 0]})
                self.assertEqual(self.post(address, "/detokenize", tokens), text)
            self.assertEqual(process.returncode, 0, log.read_text())

    def test_embeddings_upload_waits_for_continue(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "server.log"
            with running_server(
                [
                    str(SERVER),
                    "--device=task",
                    "--pool_backing=fixed",
                    "--workers=1",
                    "--listen=127.0.0.1:0",
                    f"--model={PACKAGE}",
                ],
                log,
            ) as (process, bound_address):
                self.assertIsNotNone(bound_address, log.read_text())
                address = urlsplit(f"http://{bound_address}")
                body = json.dumps(
                    {"model": "vectors", "input": ["a", "bbb"], "dimensions": 2}
                ).encode()
                with socket.create_connection((address.hostname, address.port)) as peer:
                    peer.sendall(
                        (
                            "POST /v1/embeddings HTTP/1.1\r\n"
                            f"Host: {bound_address}\r\n"
                            "Content-Type: application/json\r\n"
                            f"Content-Length: {len(body)}\r\n"
                            "Expect: 100-continue\r\n\r\n"
                        ).encode()
                    )
                    with peer.makefile("rb") as interim:
                        self.assertEqual(
                            interim.readline().split(maxsplit=2)[:2],
                            [b"HTTP/1.1", b"100"],
                        )
                        http.client.parse_headers(interim)
                    peer.sendall(body)
                    with http.client.HTTPResponse(peer) as response:
                        response.begin()
                        self.assertEqual(response.status, 200)
                        result = json.load(response)
                self.assertEqual(
                    [item["embedding"] for item in result["data"]], [[1, 1], [6, 3]]
                )
                self.assertEqual(result["usage"]["total_tokens"], 4)
            self.assertEqual(process.returncode, 0, log.read_text())

    def test_profiling_policy_is_validated_before_opening_a_device(self):
        result = subprocess.run(
            [
                str(SERVER),
                "--device=not-opened",
                "--device_profiling_mode=not-a-family",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn("unsupported profiling data family 'not-a-family'", result.stderr)
        self.assertNotIn('"event":"ready"', result.stderr)

    def test_profiling_session_encloses_server_lifetime(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "server.log"
            profile = Path(temporary) / "server.profile"
            with running_server(
                [
                    str(SERVER),
                    "--device=task",
                    "--pool_backing=fixed",
                    "--workers=1",
                    "--listen=127.0.0.1:0",
                    "--device_profiling_mode=queue-events",
                    f"--device_profiling_output={profile}",
                ],
                log,
            ) as (process, bound_address):
                self.assertIsNotNone(bound_address, log.read_text())
                address = urlsplit(f"http://{bound_address}")
                control(address, "GET", "/v1/status", 200)
            self.assertEqual(process.returncode, 0, log.read_text())
            self.assertGreater(profile.stat().st_size, 0)

    def test_late_pool_failure_retires_device_profiling_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            devices = Path(temporary) / "devices.json"
            pool = {"devices": ["cpu"], "pool_backing": "fixed"}
            devices.write_text(
                json.dumps(
                    {
                        "devices": {"cpu": {"uri": "task"}},
                        "pools": {
                            "first": pool,
                            "second": {**pool, "placement": {"host_numa": 0xFFFFFFFE}},
                        },
                    }
                )
            )
            result = subprocess.run(
                [
                    str(SERVER),
                    f"--devices={devices}",
                    "--workers=1",
                    "--print_device_statistics",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("creating serving pool 'second'", result.stderr)
            self.assertEqual(result.stderr.count("IREE HAL device statistics"), 1)
            self.assertNotIn('"event":"ready"', result.stderr)

    def test_byte_size_flags_publish_exact_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "server.log"
            with running_server(
                [
                    str(SERVER),
                    "--device=task",
                    "--pool_backing=elastic",
                    "--weight_slab_bytes=1gib",
                    "--state_slab_bytes=64mib",
                    "--memory_bytes=64gib",
                    "--workers=1",
                    "--listen=127.0.0.1:0",
                ],
                log,
            ) as (process, bound_address):
                self.assertIsNotNone(bound_address, log.read_text())
                address = urlsplit(f"http://{bound_address}")
                snapshot = control(address, "GET", "/v1/status", 200)
                memory = snapshot["server"]["resources"]["pools"][0]["memory"]
                self.assertEqual(memory["retained"]["limit_bytes"], 64 << 30)
                self.assertEqual(memory["retained"]["committed_bytes"], 0)
            self.assertEqual(process.returncode, 0, log.read_text())

    def test_empty_server_runs_external_source_and_retires(self):
        for workers in (1, 4):
            with (
                self.subTest(workers=workers),
                tempfile.TemporaryDirectory() as temporary,
            ):
                directory = Path(temporary)
                package = directory / "external package"
                package.mkdir()
                for name in (
                    "model.json",
                    "config.loom",
                    "embed.loom",
                    "prepare.loom",
                    "control.loom",
                    "tokenizer.json",
                ):
                    shutil.copyfile(PACKAGE / name, package / name)
                document = json.loads((package / "model.json").read_text())
                document.update(base_directory=str(package), admission="drained")
                if workers == 4:
                    # Native providers can mix formats. VM role files exercise
                    # format detection through their separate VM loading path.
                    for name in ("embed", "prepare", "control"):
                        encoded = package / f"{name}.loombc"
                        subprocess.run(
                            [
                                str(FORMAT),
                                str(package / f"{name}.loom"),
                                "--from=text",
                                "--to=bc",
                                f"--output={encoded}",
                            ],
                            check=True,
                        )
                        (package / f"{name}.loom").unlink()
                    document["definition"].update(
                        prepare="prepare.loombc",
                        control="control.loombc",
                        sources=["config.loom", "embed.loombc"],
                    )
                options = [
                    "--device=task",
                    "--pool_backing=fixed",
                    "--weight_slab_bytes=1gib",
                    "--state_slab_bytes=64mib",
                    "--memory_bytes=0b",
                    f"--workers={workers}",
                    "--listen=127.0.0.1:0",
                    "--workspace_idle_ms=1",
                ]
                if workers == 4:
                    (directory / "server flags.txt").write_text(
                        "\n".join(options) + "\n"
                    )
                    options = ["--flagfile=server flags.txt"]
                log = directory / "server.log"
                with running_server([str(SERVER), *options], log, cwd=directory) as (
                    process,
                    bound_address,
                ):
                    self.assertIsNotNone(bound_address, log.read_text())
                    address = urlsplit(f"http://{bound_address}")
                    self.assertEqual(
                        control(address, "GET", "/readyz", 200), {"status": "ready"}
                    )
                    self.assertEqual(
                        control(address, "GET", "/v1/models", 200)["data"], []
                    )
                    for path in ("/health", "/v1/health", "/ready", "/v1/ready"):
                        control(address, "GET", path, 503)
                    self.assertEqual(
                        control(address, "GET", "/v1/status", 200)["server"][
                            "resources"
                        ]["pools"][0]["idle"],
                        {"workspace_ms": 1, "parameter_ms": 0},
                    )
                    registration = self.post(
                        address,
                        "/v1/models/register",
                        document,
                        expected=202,
                    )
                    self.assertEqual(registration["loom"]["registration"], "registered")
                    self.assertEqual(
                        registration["loom"]["status"]["admission"], "drained"
                    )
                    control(address, "GET", "/ready", 503)
                    self.assertEqual(
                        control(address, "GET", "/v1/models", 200)["data"], []
                    )
                    self.assertEqual(
                        control(address, "GET", "/v1/status", 200)["data"][0]["id"],
                        "vectors",
                    )
                    self.post(address, "/v1/models/undrain", {"model": "vectors"})
                    # Launchers wait for a model before issuing the first inference.
                    while not control(address, "GET", "/models", 200)["data"]:
                        entry = control(address, "GET", "/v1/status", 200)["data"][0]
                        self.assertNotIn("error", entry["loom"])
                    for path in ("/health", "/v1/health"):
                        self.assertEqual(
                            control(address, "GET", path, 200), {"status": "ok"}
                        )
                    for path in ("/ready", "/v1/ready"):
                        self.assertEqual(
                            control(address, "GET", path, 200),
                            {"status": "ready", "model": "vectors"},
                        )
                    for inputs, expected in (
                        (["a", "bbb"], [[1, 1], [6, 3]]),
                        (["ab"], [[3, 2]]),
                    ):
                        result = self.post(
                            address,
                            "/v1/embeddings",
                            {"model": "vectors", "input": inputs, "dimensions": 2},
                        )
                        self.assertEqual(
                            [item["embedding"] for item in result["data"]], expected
                        )
                        self.assertEqual(
                            [item["index"] for item in result["data"]],
                            list(range(len(inputs))),
                        )
                        token_count = sum(len(value) for value in inputs)
                        self.assertEqual(
                            result["usage"],
                            {
                                "prompt_tokens": token_count,
                                "total_tokens": token_count,
                            },
                        )
                    catalog = control(address, "GET", "/v1/models", 200)
                    self.assertEqual(control(address, "GET", "/models", 200), catalog)
                    model = catalog["data"][0]
                    self.assertEqual(model["id"], "vectors")
                    self.assertEqual(model["object"], "model")
                    self.assertGreater(model["created"], 0)
                    self.assertEqual(model["created"], registration["created"])
                    self.assertEqual(model["owned_by"], "local")
                    self.assertEqual(model["input_modalities"], ["text"])
                    self.assertEqual(model["output_modalities"], ["embedding"])
                    self.assertEqual(
                        model["architecture"]["input_modalities"], ["text"]
                    )
                    self.assertEqual(
                        model["architecture"]["output_modalities"], ["embedding"]
                    )
                    self.assertNotIn("context_length", model)
                    self.post(address, "/v1/models/drain", {"model": "vectors"})
                    control(address, "GET", "/ready", 503)
                    control(address, "GET", "/health", 503)
                    self.assertEqual(
                        control(address, "GET", "/v1/models", 200)["data"][0]["id"],
                        "vectors",
                    )
                    self.post(
                        address,
                        "/v1/models/unregister",
                        {"model": "vectors"},
                        expected=202,
                    )
                    while control(address, "GET", "/v1/status", 200)["data"]:
                        pass
                    control(address, "GET", "/v1/ready", 503)
                    self.assertEqual(
                        control(address, "GET", "/healthz", 200), {"status": "ready"}
                    )
                self.assertEqual(process.returncode, 0, log.read_text())

    def test_model_directory_and_explicit_file_execute_from_their_own_base(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            package = directory / "model package"
            shutil.copytree(PACKAGE, package, copy_function=shutil.copyfile)
            document = json.loads((package / "model.json").read_text())
            document["name"] = "explicit-file"
            (package / "deployment.json").write_text(json.dumps(document))
            cases = (
                ("relative", "model package", directory, "vectors"),
                ("absolute", str(package), directory, "vectors"),
                ("trailing", str(package) + "/", directory, "vectors"),
                ("current", ".", package, "vectors"),
                (
                    "explicit",
                    str(package / "deployment.json"),
                    directory,
                    "explicit-file",
                ),
            )
            for name, model_path, working_directory, model in cases:
                with self.subTest(name=name):
                    log = directory / f"{name}.log"
                    with running_server(
                        [
                            str(SERVER),
                            "--device=task",
                            "--pool_backing=fixed",
                            "--workers=1",
                            "--listen=127.0.0.1:0",
                            f"--model={model_path}",
                        ],
                        log,
                        cwd=working_directory,
                    ) as (process, bound_address):
                        self.assertIsNotNone(bound_address, log.read_text())
                        address = urlsplit(f"http://{bound_address}")
                        result = self.post(
                            address,
                            "/v1/embeddings",
                            {"model": model, "input": "ab", "dimensions": 2},
                        )
                        self.assertEqual(result["data"][0]["embedding"], [3, 2])
                    self.assertEqual(process.returncode, 0, log.read_text())

    def test_model_directory_requires_its_model_json_before_listening(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            package = directory / "model package"
            package.mkdir()
            shutil.copyfile(PACKAGE / "model.json", package / "other.json")
            nested = package / "nested"
            nested.mkdir()
            shutil.copyfile(PACKAGE / "model.json", nested / "model.json")
            for state in ("missing", "malformed"):
                with self.subTest(state=state):
                    if state == "malformed":
                        (package / "model.json").write_text("{")
                    result = subprocess.run(
                        [str(SERVER), f"--model={package}"],
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(result.returncode, 0, result.stderr)
                    self.assertNotIn("--device is required", result.stderr)
                    self.assertNotIn('"event":"ready"', result.stderr)
                    if state == "missing":
                        self.assertIn(str(package / "model.json"), result.stderr)

    def test_diagnostics_follow_the_operation_and_listener(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            document = json.loads((PACKAGE / "model.json").read_text())
            document.update(name="incomplete", base_directory=str(PACKAGE))
            missing = "missing-prepare.loom"
            document["definition"]["prepare"] = missing
            incomplete = directory / "incomplete.json"
            incomplete.write_text(json.dumps(document))
            log = directory / "server.log"
            with running_server(
                [
                    str(SERVER),
                    "--device=task",
                    "--workers=1",
                    "--pool_backing=fixed",
                    "--heartbeat_ms=0",
                    "--listen=manage+infer@127.0.0.1:0",
                    "--listen=observe@127.0.0.1:0",
                    "--listen=infer@127.0.0.1:0",
                    f"--model={incomplete}",
                    f"--model={PACKAGE}",
                ],
                log,
            ) as (process, bound_address):
                self.assertIsNotNone(bound_address, log.read_text())
                operator = urlsplit(f"http://{bound_address}")
                listeners = control(operator, "GET", "/v1/status", 200)["server"][
                    "resources"
                ]["listeners"]
                monitor, engine = [
                    urlsplit("http://" + item["address"]) for item in listeners[1:]
                ]
                for path in ("/v1/status", "/v1/config", "/logz"):
                    control(engine, "GET", path, 403)
                control(monitor, "GET", "/v1/config", 403)

                def state(client):
                    models = control(client, "GET", "/v1/status", 200)["data"]
                    return next(
                        (
                            model["loom"]
                            for model in models
                            if model["id"] == "incomplete"
                        ),
                        None,
                    )

                payload = {"input": ["ab"], "dimensions": 2}
                unavailable = {**payload, "model": "incomplete"}
                for client in (engine, operator):
                    error = self.post(
                        client, "/v1/embeddings", unavailable, expected=503
                    )
                    self.assertEqual(error["error"]["message"], "model is unavailable")
                original = state(operator)
                self.assertIn(missing, original["error"]["message"])
                self.assertEqual(
                    state(monitor)["error"],
                    {"code": 5, "message": "model preparation failed"},
                )

                # Reuse the name with a compiler diagnostic instead of a missing file.
                self.post(
                    operator, "/v1/models/unregister", {"model": "incomplete"}, 202
                )
                while state(operator) is not None:
                    pass
                source = directory / "invalid-source.loom"
                source.write_text("this is not a source program\n")
                document["definition"]["prepare"] = "prepare.loom"
                document["definition"]["sources"][-1] = str(source)
                self.post(operator, "/v1/models/register", document, 202)
                error = self.post(engine, "/v1/embeddings", unavailable, expected=503)
                self.assertEqual(error["error"]["message"], "model is unavailable")
                replacement = state(operator)
                self.assertNotEqual(replacement["incarnation"], original["incarnation"])
                self.assertNotIn(missing, json.dumps(replacement))
                report = replacement["compilation"]
                self.assertIn(source.name, json.dumps(report["diagnostics"]))
                observed = state(monitor)
                self.assertNotIn(source.name, json.dumps(observed))
                self.assertEqual(
                    observed["compilation"],
                    {
                        **report,
                        "omitted_diagnostics": report["omitted_diagnostics"]
                        + len(report["diagnostics"]),
                        "diagnostics": [],
                    },
                )

                # Input feedback goes to the requester. Both histories still
                # account for the rejection and its status.
                query = {**payload, "model": "vectors"}
                field = "caller-supplied-key"
                rejected = self.post(engine, "/v1/embeddings", {**query, field: 1}, 400)
                self.assertIn(field, rejected["error"]["message"])
                polled = LogClient(operator.geturl(), timeout=None).poll("vectors")
                with LogClient(monitor.geturl(), timeout=None).stream(
                    "vectors"
                ) as stream:
                    streamed = stream.read()
                for batch in (polled, streamed):
                    self.assertNotIn(field, json.dumps(batch.records))
                    errors = [r for r in batch.records if r["event"] == "error"]
                    ends = [r for r in batch.records if r["event"] == "request_end"]
                    self.assertEqual(errors, [])
                    self.assertEqual([r["status"] for r in ends], [3])
                    self.assertEqual(ends[0]["outcome"], "rejected")
                result = self.post(engine, "/v1/embeddings", query)
                self.assertEqual(result["data"][0]["embedding"], [3, 2])
            self.assertEqual(process.returncode, 0, log.read_text())

    def test_repeated_documents_share_cli_and_http_registration(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            documents = []
            device_keys = ("cpu.primary", "cpu.secondary")
            pool_keys = ("foreground", "background", "isolated")
            for index, name in enumerate(("alpha", "beta")):
                package = directory / "models" / name
                shutil.copytree(PACKAGE, package, copy_function=shutil.copyfile)
                document = json.loads((package / "model.json").read_text())
                document["name"] = name
                document["device"] = device_keys[index]
                document["pool"] = pool_keys[1 - index]
                (package / "model.json").write_text(json.dumps(document))
                documents.append((package, document))
            settings = directory / "settings"
            settings.mkdir()
            (settings / "devices.json").write_text(
                json.dumps(
                    {
                        "wait_mode": "blocking",
                        "devices": {key: {"uri": "task"} for key in device_keys},
                        "pools": {
                            pool_keys[0]: {
                                "devices": list(device_keys),
                                "pool_backing": "fixed",
                            },
                            pool_keys[1]: {
                                "devices": list(device_keys),
                                "pool_backing": "fixed",
                                "weight_slab_bytes": "1gib",
                                "state_slab_bytes": "64mib",
                                "memory_bytes": "0b",
                                "workspace_idle_ms": 60000,
                                "parameter_idle_ms": 120000,
                            },
                            pool_keys[2]: {
                                "devices": [device_keys[0]],
                                "pool_backing": "fixed",
                            },
                        },
                    }
                )
            )
            # Flagfile arguments keep ordinary process-CWD semantics; the model
            # document's own references instead use its containing directory.
            (settings / "server.flags").write_text("--model=models/alpha\n")
            log = directory / "server.log"
            with running_server(
                [
                    str(SERVER),
                    "--devices=settings/devices.json",
                    "--wait_mode=active",
                    "--workers=2",
                    "--listen=127.0.0.1:0",
                    "--flagfile=settings/server.flags",
                    "--model=models/beta/model.json",
                ],
                log,
                cwd=directory,
            ) as (process, bound_address):
                self.assertIsNotNone(bound_address, log.read_text())
                address = urlsplit(f"http://{bound_address}")
                snapshot = control(address, "GET", "/v1/status", 200)
                devices = snapshot["server"]["resources"]["devices"]
                pools = snapshot["server"]["resources"]["pools"]
                self.assertEqual(
                    [device["key"] for device in devices], list(device_keys)
                )
                self.assertEqual([pool["key"] for pool in pools], list(pool_keys))
                self.assertEqual(
                    [pool["devices"] for pool in pools], [[0, 1], [0, 1], [0]]
                )
                self.assertEqual(
                    [pool["idle"] for pool in pools],
                    [
                        {"workspace_ms": 0, "parameter_ms": 0},
                        {"workspace_ms": 60000, "parameter_ms": 120000},
                        {"workspace_ms": 0, "parameter_ms": 0},
                    ],
                )
                self.assertEqual(
                    [device["driver"] for device in devices], ["task", "task"]
                )
                self.assertEqual(
                    {entry["id"]: entry["loom"]["pool"] for entry in snapshot["data"]},
                    {"alpha": pool_keys[1], "beta": pool_keys[0]},
                )
                self.assertEqual(
                    {
                        entry["id"]: entry["loom"]["device"]
                        for entry in snapshot["data"]
                    },
                    {"alpha": device_keys[0], "beta": device_keys[1]},
                )

                # Both admission modes reject ambiguous/out-of-group bindings
                # before publishing a slot, even when no model I/O is needed.
                for admission in ("open", "drained"):
                    for binding in ({}, {"device": "absent"}, {"device": 0}):
                        invalid = dict(documents[0][1])
                        invalid.pop("device")
                        invalid.update(
                            name="invalid",
                            admission=admission,
                            base_directory=str(documents[0][0]),
                            **binding,
                        )
                        self.post(address, "/v1/models/register", invalid, expected=400)
                    for binding in (
                        {},
                        {"pool": "absent"},
                        {"pool": 0},
                        {"pool": pool_keys[2]},
                    ):
                        invalid = dict(documents[1][1])
                        invalid.pop("pool")
                        invalid.update(
                            name="invalid",
                            admission=admission,
                            base_directory=str(documents[1][0]),
                            **binding,
                        )
                        self.post(address, "/v1/models/register", invalid, expected=400)
                self.assertEqual(
                    len(control(address, "GET", "/v1/status", 200)["data"]), 2
                )
                self.post(
                    address,
                    "/v1/pools/trim",
                    {
                        "pool": 0,
                        "target_bytes": 0,
                    },
                    expected=400,
                )
                self.post(
                    address,
                    "/v1/pools/trim",
                    {
                        "pool": "absent",
                        "target_bytes": 0,
                    },
                    expected=404,
                )
                trimmed = self.post(
                    address,
                    "/v1/pools/trim",
                    {
                        "pool": pool_keys[1],
                        "target_bytes": 0,
                    },
                )
                self.assertEqual(trimmed["pool"], pools[1])
                programs_trimmed = self.post(
                    address, "/v1/devices/trim", {"device": device_keys[1]}
                )
                self.assertEqual(programs_trimmed, {"device": devices[1]})
                self.assertEqual(
                    control(address, "GET", "/v1/status", 200)["server"]["resources"][
                        "pools"
                    ],
                    pools,
                )
                self.assertEqual(
                    control(address, "GET", "/healthz", 200), {"status": "ready"}
                )

                def reservations():
                    snapshot = control(address, "GET", "/v1/status", 200)
                    return [
                        pool["memory"]["workspace"]["reserve_count"]
                        for pool in snapshot["server"]["resources"]["pools"]
                    ]

                for index, name in enumerate(("alpha", "beta")):
                    before = reservations()
                    result = self.post(
                        address,
                        "/v1/embeddings",
                        {"model": name, "input": "ab", "dimensions": 2},
                    )
                    self.assertEqual(result["data"][0]["embedding"], [3, 2])
                    after = reservations()
                    self.assertGreater(after[1 - index], before[1 - index])
                    self.assertEqual(after[index], before[index])
                    self.assertEqual(after[2], before[2])
                self.assertEqual(
                    control(address, "GET", "/ready", 200), {"status": "ready"}
                )
                self.post(
                    address, "/v1/models/unregister", {"model": "alpha"}, expected=202
                )
                self.assertEqual(
                    control(address, "GET", "/ready", 200),
                    {"status": "ready", "model": "beta"},
                )
                while any(
                    entry["id"] == "alpha"
                    for entry in control(address, "GET", "/v1/status", 200)["data"]
                ):
                    pass
                before = reservations()
                result = self.post(
                    address,
                    "/v1/embeddings",
                    {"model": "beta", "input": "bbb", "dimensions": 2},
                )
                self.assertEqual(result["data"][0]["embedding"], [6, 3])
                after = reservations()
                self.assertGreater(after[0], before[0])
                self.assertEqual(after[1:], before[1:])
                package, document = documents[0]
                # HTTP has no file containing the object to supply its base.
                self.post(address, "/v1/models/register", document, expected=400)
                document["base_directory"] = str(package)
                # Two execution devices now use the same explicit owner. No
                # second pool or copied payload is introduced for the binding.
                document["pool"] = pool_keys[0]
                self.post(address, "/v1/models/register", document, expected=202)
                before = reservations()
                result = self.post(
                    address,
                    "/v1/embeddings",
                    {"model": "alpha", "input": "bbb", "dimensions": 2},
                )
                self.assertEqual(result["data"][0]["embedding"], [6, 3])
                after = reservations()
                self.assertGreater(after[0], before[0])
                self.assertEqual(after[1:], before[1:])
            self.assertEqual(process.returncode, 0, log.read_text())

    @staticmethod
    def post(address, path, body, expected=200):
        return control(
            address,
            "POST",
            path,
            expected,
            body=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )


if __name__ == "__main__":
    unittest.main()
