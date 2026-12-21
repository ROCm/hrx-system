// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/pci_product_ids.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The database format version this lookup understands.
#define AMDF_PCI_IDS_VERSION "1.0.0"

// Upper bound on a database file. Current databases are tens of kilobytes.
#define AMDF_PCI_IDS_MAX_FILE_SIZE ((size_t)(4u * 1024u * 1024u))

static bool amdf_pci_ids_is_blank(char value) {
  return value == ' ' || value == '\t';
}

static const char* amdf_pci_ids_skip_blanks(const char* text) {
  while (amdf_pci_ids_is_blank(*text)) {
    ++text;
  }
  return text;
}

// Parses one hexadecimal field at |text| that must end at |terminator|.
// Returns the position of the terminator, or NULL when the field is malformed
// or does not fit in 32 bits.
static const char* amdf_pci_ids_parse_hex_field(const char* text,
                                                char terminator,
                                                uint32_t* out_value) {
  text = amdf_pci_ids_skip_blanks(text);
  uint32_t value = 0;
  size_t digit_count = 0;
  for (;; ++text, ++digit_count) {
    const char c = *text;
    uint32_t digit;
    if (c >= '0' && c <= '9') {
      digit = (uint32_t)(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      digit = (uint32_t)(c - 'a') + 10u;
    } else if (c >= 'A' && c <= 'F') {
      digit = (uint32_t)(c - 'A') + 10u;
    } else {
      break;
    }
    if (digit_count == 8) {
      return NULL;
    }
    value = (value << 4) | digit;
  }
  if (digit_count == 0 || *text != terminator) {
    return NULL;
  }
  *out_value = value;
  return text;
}

// Returns true when |name| can be stored as an endpoint name.
static bool amdf_pci_ids_is_valid_name(const char* name) {
  if (!*name) {
    return false;
  }
  size_t length = 0;
  for (; name[length]; ++length) {
    const unsigned char c = (unsigned char)name[length];
    if (c < 32 || c == 127) {
      return false;
    }
  }
  return length < AMDF_ENDPOINT_NAME_CAPACITY;
}

// Parses a `first, second, name` record. Returns false for a malformed record
// or one whose identifiers exceed their PCI widths. |max_second| is the
// largest valid second identifier: a revision for devices, a subsystem
// device for boards.
static bool amdf_pci_ids_parse_record(const char* line, uint32_t max_second,
                                      uint32_t* out_first, uint32_t* out_second,
                                      const char** out_name) {
  uint32_t first = 0, second = 0;
  const char* cursor = amdf_pci_ids_parse_hex_field(line, ',', &first);
  if (!cursor) {
    return false;
  }
  cursor = amdf_pci_ids_parse_hex_field(cursor + 1, ',', &second);
  if (!cursor) {
    return false;
  }
  if (first > 0xFFFFu || second > max_second) {
    return false;
  }
  *out_first = first;
  *out_second = second;
  *out_name = amdf_pci_ids_skip_blanks(cursor + 1);
  return true;
}

// Takes ownership of |lines|, splitting it at line terminators in place.
static bool amdf_pci_ids_adopt(char* lines, size_t length,
                               amdf_pci_ids_t* out_ids) {
  if (memchr(lines, '\0', length)) {
    free(lines);
    return false;
  }
  for (size_t i = 0; i < length; ++i) {
    if (lines[i] == '\n' || lines[i] == '\r') {
      lines[i] = '\0';
    }
  }
  lines[length] = '\0';
  out_ids->lines = lines;
  out_ids->length = length + 1;
  return true;
}

bool amdf_pci_ids_parse(const char* text, size_t length,
                        amdf_pci_ids_t* out_ids) {
  out_ids->lines = NULL;
  out_ids->length = 0;
  if (length >= AMDF_PCI_IDS_MAX_FILE_SIZE) {
    return false;
  }
  char* lines = (char*)malloc(length + 1);
  if (!lines) {
    return false;
  }
  memcpy(lines, text, length);
  return amdf_pci_ids_adopt(lines, length, out_ids);
}

bool amdf_pci_ids_load_file(const char* path, amdf_pci_ids_t* out_ids) {
  out_ids->lines = NULL;
  out_ids->length = 0;
  FILE* file = fopen(path, "rb");
  if (!file) {
    return false;
  }
  size_t capacity = 64u * 1024u;
  size_t length = 0;
  char* buffer = (char*)malloc(capacity + 1);
  while (buffer) {
    length += fread(buffer + length, 1, capacity - length, file);
    if (length < capacity) {
      break;
    }
    if (capacity >= AMDF_PCI_IDS_MAX_FILE_SIZE) {
      free(buffer);
      buffer = NULL;
      break;
    }
    capacity *= 2;
    char* grown = (char*)realloc(buffer, capacity + 1);
    if (!grown) {
      free(buffer);
    }
    buffer = grown;
  }
  const bool read_failed = ferror(file) != 0;
  fclose(file);
  if (!buffer) {
    return false;
  }
  if (read_failed) {
    free(buffer);
    return false;
  }
  return amdf_pci_ids_adopt(buffer, length, out_ids);
}

void amdf_pci_ids_release(amdf_pci_ids_t* ids) {
  free(ids->lines);
  ids->lines = NULL;
  ids->length = 0;
}

const char* amdf_pci_ids_lookup(const amdf_pci_ids_t* ids,
                                const amdf_pci_info_t* pci) {
  if (!ids->lines) {
    return NULL;
  }
  const char* line = ids->lines;
  const char* const end = ids->lines + ids->length;
  bool version_seen = false;
  // The name of the first record for this device and revision, once found.
  const char* device_name = NULL;
  for (; line < end; line += strlen(line) + 1) {
    if (!*line || *line == '#') {
      continue;
    }
    if (!version_seen) {
      if (strcmp(line, AMDF_PCI_IDS_VERSION) != 0) {
        return NULL;
      }
      version_seen = true;
      continue;
    }
    uint32_t first = 0, second = 0;
    const char* name = NULL;
    if (amdf_pci_ids_is_blank(*line)) {
      // A board record of the device found above. Indented comments and
      // malformed records are skipped.
      if (device_name &&
          amdf_pci_ids_parse_record(line, 0xFFFFu, &first, &second, &name) &&
          first == pci->subsystem_vendor_id &&
          second == pci->subsystem_device_id) {
        return amdf_pci_ids_is_valid_name(name) ? name : NULL;
      }
      continue;
    }
    if (device_name) {
      // The matching device has no board for this subsystem.
      break;
    }
    if (amdf_pci_ids_parse_record(line, 0xFFu, &first, &second, &name) &&
        first == pci->device_id && second == pci->revision_id) {
      if (!amdf_pci_ids_is_valid_name(name)) {
        return NULL;
      }
      device_name = name;
    }
  }
  return device_name;
}
