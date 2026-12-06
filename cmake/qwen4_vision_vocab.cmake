function(tinystrata_qwen4_vision_vocab llama_source)
  # The Qwen4 vocabulary uses the Qwen3.5 pre-tokenizer with exact-token lookup
  # before BPE merges. mtmd uses the loaded vocabulary for image markers.
  # Patch a generated copy so shared GGML checkouts stay untouched.
  set(_vocab_source "${llama_source}/src/llama-vocab.cpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_vocab_source}")
  file(READ "${_vocab_source}" _vocab)
  set(_qwen35 "                    tokenizer_pre == \"qwen35\") {\n                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n                clean_spaces = false;")
  string(FIND "${_vocab}" "${_qwen35}" _qwen35_at)
  if(_qwen35_at LESS 0)
    message(FATAL_ERROR "The pinned llama.cpp Qwen3.5 vocabulary entry changed; check Qwen4 image tokenization")
  endif()
  string(REPLACE "${_qwen35}"
    "                    tokenizer_pre == \"qwen35\" || tokenizer_pre == \"qwen4\") {\n                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n                clean_spaces = false;\n                ignore_merges = tokenizer_pre == \"qwen4\";"
    _vocab "${_vocab}")
  set(_qwen4_vocab "${CMAKE_CURRENT_BINARY_DIR}/vision-llama/llama-vocab.cpp")
  file(CONFIGURE OUTPUT "${_qwen4_vocab}" CONTENT "${_vocab}" @ONLY)
  get_target_property(_llama_sources llama SOURCES)
  list(REMOVE_ITEM _llama_sources "llama-vocab.cpp")
  list(APPEND _llama_sources "${_qwen4_vocab}")
  set_property(TARGET llama PROPERTY SOURCES "${_llama_sources}")
  set_property(SOURCE "${_qwen4_vocab}" TARGET_DIRECTORY llama PROPERTY SKIP_UNITY_BUILD_INCLUSION ON)
endfunction()
