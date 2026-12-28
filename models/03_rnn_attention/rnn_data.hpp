/**
 * @file rnn_data.hpp
 * @brief Forwarding declarations re-exporting shared ai::models sequence task utilities into
 *        ai::rnn for Stage 3 API compatibility.
 */

#pragma once

#include "sequence_task_data.hpp"

namespace ai::rnn {

/// Stage 3 alias for ai::models::TaskType.
using TaskType = ai::models::TaskType;

/// Stage 3 alias for ai::models::ModelMode.
using ModelMode = ai::models::ModelMode;

/// Stage 3 alias for ai::models::TaskSplits.
using TaskSplits = ai::models::TaskSplits;

/// Stage 3 alias for ai::models::DecoderBatchTensors.
using DecoderBatchTensors = ai::models::DecoderBatchTensors;

using ai::models::encode_vocab_bytes_hex;
using ai::models::generate_task_data;
using ai::models::load_tsv_task_data;
using ai::models::split_decoder_targets;
using ai::models::to_string;

}  // namespace ai::rnn
