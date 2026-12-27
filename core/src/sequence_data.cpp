#include "ai/sequence_data.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai {

namespace {

template <typename SampleAccessor>
void fill_padded_field(std::size_t batch_size,
                       const SampleAccessor& get_sample,
                       bool is_input,
                       std::size_t max_len,
                       std::int32_t pad_value,
                       IntTensor& values,
                       IntTensor& mask) {
    const TensorShape field_shape({batch_size, max_len});
    if (max_len == 0) {
        values = IntTensor(field_shape);
        mask = IntTensor(field_shape);
        return;
    }

    values = IntTensor::uninitialized(field_shape);
    mask = IntTensor::uninitialized(field_shape);

    std::int32_t* val_ptr = values.data();
    std::int32_t* mask_ptr = mask.data();
    for (std::size_t b = 0; b < batch_size; ++b) {
        const SequenceSample& sample = get_sample(b);
        const std::vector<std::int32_t>& seq = is_input ? sample.input : sample.target;
        const std::size_t len = seq.size();
        const std::size_t row_offset = b * max_len;
        if (len > 0) {
            std::memcpy(val_ptr + row_offset, seq.data(), len * sizeof(std::int32_t));
            std::fill_n(mask_ptr + row_offset, len, std::int32_t{0});
        }
        const std::size_t pad_len = max_len - len;
        if (pad_len > 0) {
            std::fill_n(val_ptr + row_offset + len, pad_len, pad_value);
            std::fill_n(mask_ptr + row_offset + len, pad_len, std::int32_t{1});
        }
    }
}

template <typename SampleAccessor>
PaddedBatch pad_collate_impl(std::size_t batch_size,
                             const SampleAccessor& get_sample,
                             std::int32_t pad_id,
                             std::int32_t ignore_index) {
    if (pad_id < 0) {
        throw std::invalid_argument("pad_collate pad_id must be non-negative");
    }

    PaddedBatch batch;
    batch.input_lengths.reserve(batch_size);
    batch.target_lengths.reserve(batch_size);

    std::size_t max_in_len = 0;
    std::size_t max_tgt_len = 0;
    for (std::size_t b = 0; b < batch_size; ++b) {
        const SequenceSample& sample = get_sample(b);
        batch.input_lengths.push_back(sample.input.size());
        batch.target_lengths.push_back(sample.target.size());
        max_in_len = std::max(max_in_len, sample.input.size());
        max_tgt_len = std::max(max_tgt_len, sample.target.size());
    }

    fill_padded_field(
        batch_size, get_sample, true, max_in_len, pad_id, batch.inputs, batch.padding_mask);
    fill_padded_field(batch_size,
                      get_sample,
                      false,
                      max_tgt_len,
                      ignore_index,
                      batch.targets,
                      batch.target_padding_mask);
    return batch;
}

}  // namespace

PaddedBatch pad_collate(std::span<const SequenceSample> samples,
                        std::int32_t pad_id,
                        std::int32_t ignore_index) {
    if (samples.empty()) {
        throw std::invalid_argument("pad_collate samples must be non-empty");
    }
    return pad_collate_impl(
        samples.size(),
        [&samples](std::size_t b) -> const SequenceSample& { return samples[b]; },
        pad_id,
        ignore_index);
}

SequenceDataset::SequenceDataset(std::vector<SequenceSample> samples)
    : samples_(std::move(samples)) {}

std::size_t SequenceDataset::size() const noexcept {
    return samples_.size();
}

bool SequenceDataset::empty() const noexcept {
    return samples_.empty();
}

const SequenceSample& SequenceDataset::at(std::size_t index) const {
    if (index >= samples_.size()) {
        throw std::out_of_range("SequenceDataset index out of range");
    }
    return samples_[index];
}

const SequenceSample& SequenceDataset::operator[](std::size_t index) const noexcept {
    return samples_[index];
}

PaddedBatch SequenceDataset::get_batch(std::span<const std::size_t> indices,
                                       std::int32_t pad_id,
                                       std::int32_t ignore_index) const {
    if (indices.empty()) {
        throw std::invalid_argument("SequenceDataset::get_batch indices must be non-empty");
    }
    for (const std::size_t idx : indices) {
        if (idx >= samples_.size()) {
            throw std::out_of_range("SequenceDataset::get_batch sample index out of range");
        }
    }
    return pad_collate_impl(
        indices.size(),
        [this, &indices](std::size_t b) -> const SequenceSample& { return samples_[indices[b]]; },
        pad_id,
        ignore_index);
}

}  // namespace ai
