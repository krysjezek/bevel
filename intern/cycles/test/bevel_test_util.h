/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <type_traits>

#include <gtest/gtest.h>

#include "graph/node_type.h"
#include "util/math.h"
#include "util/param.h"

CCL_NAMESPACE_BEGIN

inline constexpr int BEVEL_VERSION_MAJOR = 0;
inline constexpr int BEVEL_VERSION_MINOR = 1;
inline constexpr int BEVEL_VERSION_PATCH = 0;
inline constexpr const char *BEVEL_VERSION_STRING = "0.1.0";

inline bool bevel_is_finite(const float3 v)
{
  return isfinite_safe(v);
}

template<typename T> inline bool bevel_socket_type_matches(const SocketType::Type type)
{
  if constexpr (std::is_same_v<T, bool>) {
    return type == SocketType::BOOLEAN;
  }
  else if constexpr (std::is_same_v<T, int>) {
    return type == SocketType::INT || type == SocketType::ENUM;
  }
  else if constexpr (std::is_same_v<T, float>) {
    return type == SocketType::FLOAT;
  }
  else {
    static_assert(!std::is_same_v<T, T>,
                  "bevel_socket_default only supports bool, int, and float");
    return false;
  }
}

/* Return the default value of input socket `socket_name` on `type`, or emit a
 * non-fatal gtest failure naming `socket_name` and return `T()`. */
template<typename T> inline T bevel_socket_default(const NodeType *type, const char *socket_name)
{
  if (type == nullptr) {
    ADD_FAILURE() << "NodeType is null when looking up socket '" << socket_name << "'";
    return T();
  }

  const SocketType *socket = type->find_input(ustring(socket_name));
  if (socket == nullptr) {
    ADD_FAILURE() << "Missing socket '" << socket_name << "' on node type '" << type->name << "'";
    return T();
  }

  if (!bevel_socket_type_matches<T>(socket->type)) {
    ADD_FAILURE() << "Socket '" << socket_name << "' on node type '" << type->name
                  << "' has unexpected type " << SocketType::type_name(socket->type);
    return T();
  }

  if (socket->default_value == nullptr) {
    ADD_FAILURE() << "Socket '" << socket_name << "' on node type '" << type->name
                  << "' has null default_value";
    return T();
  }

  return *static_cast<const T *>(socket->default_value);
}

CCL_NAMESPACE_END
