/**
 * @file sequence_data.hpp
 * @brief Variable-length sequence samples, padding collation, and SequenceDataset storage.
 */

#pragma once

#include "ai/tensor.hpp"
#include "ai/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ai {

/**
 * @brief Single variable-length sequence pair containing source and target token IDs.
 */
struct SequenceSample {
    std::vector<std::int32_t> input;   ///< Source token ID sequence (may be empty).
    std::vector<std::int32_t> target;  ///< Target token ID sequence (may be empty).
};

/**
 * @brief Padded mini-batch produced by pad_collate() for variable-length sequence models.
 *
 * Both padding_mask and target_padding_mask follow the same convention used by attention layers:
 * 1 marks a `<pad>`/ignored position and 0 marks a valid token position.
 */
struct PaddedBatch {
    IntTensor inputs;               ///< Padded input token IDs of shape (B, T_in_max).
    IntTensor targets;              ///< Padded target token IDs of shape (B, T_tgt_max).
    IntTensor padding_mask;         ///< Input mask (B, T_in_max): 1 for `<pad>`, 0 for valid.
    IntTensor target_padding_mask;  ///< Target mask (B, T_tgt_max): 1 for `<pad>`/ignored, 0 valid.
    std::vector<std::size_t> input_lengths;   ///< Original unpadded input lengths (size B).
    std::vector<std::size_t> target_lengths;  ///< Original unpadded target lengths (size B).
};

/**
 * @brief Pads a non-empty span of variable-length SequenceSamples into rectangular (B, T_max)
 *        IntTensors with aligned padding masks.
 *
 * When every input (or target) sequence in samples is empty (T_max == 0), the corresponding
 * IntTensors are constructed with empty shape (B, 0) and data() == nullptr without performing
 * any pointer dereferences or memcpy calls.
 *
 * @param samples Non-empty span of SequenceSample items to collate.
 * @param pad_id Token ID written to trailing input pad positions (must be >= 0).
 * @param ignore_index Target value written to trailing target pad positions (may be negative,
 *        e.g. -100, or kPadTokenId).
 * @return PaddedBatch containing padded IDs, masks (1 = `<pad>`, 0 = valid), and original lengths.
 * @throws std::invalid_argument If samples is empty or pad_id < 0.
 */
[[nodiscard]] PaddedBatch pad_collate(std::span<const SequenceSample> samples,
                                      std::int32_t pad_id = kPadTokenId,
                                      std::int32_t ignore_index = kPadTokenId);

/**
 * @brief In-memory container holding variable-length SequenceSample entries.
 *
 * Does not inherit from ai::Dataset because samples yield variable-length padded integer
 * batches rather than fixed-shape floating-point Tensors. Non-copyable to avoid accidental
 * deep copies while supporting noexcept moves.
 */
class SequenceDataset {
public:
    /**
     * @brief Constructs a SequenceDataset taking ownership of samples.
     * @param samples Vector of SequenceSample entries (may be empty).
     */
    explicit SequenceDataset(std::vector<SequenceSample> samples);

    SequenceDataset(const SequenceDataset&) = delete;
    SequenceDataset& operator=(const SequenceDataset&) = delete;

    /**
     * @brief Move-constructs a SequenceDataset transferring ownership of stored samples.
     * @param other Source SequenceDataset left in a valid empty state.
     */
    SequenceDataset(SequenceDataset&& other) noexcept = default;

    /**
     * @brief Move-assigns a SequenceDataset transferring ownership of stored samples.
     * @param other Source SequenceDataset left in a valid empty state.
     * @return Reference to *this.
     */
    SequenceDataset& operator=(SequenceDataset&& other) noexcept = default;

    /**
     * @brief Returns the number of stored sequence samples.
     * @return Sample count.
     */
    [[nodiscard]] std::size_t size() const noexcept;

    /**
     * @brief Reports whether the dataset contains zero samples.
     * @return True if size() == 0; false otherwise.
     */
    [[nodiscard]] bool empty() const noexcept;

    /**
     * @brief Returns bounds-checked read-only access to the sample at index.
     * @param index Zero-based sample index.
     * @return Const reference to the SequenceSample.
     * @throws std::out_of_range If index >= size().
     */
    [[nodiscard]] const SequenceSample& at(std::size_t index) const;

    /**
     * @brief Returns unchecked read-only access to the sample at index.
     * @param index Zero-based sample index (must satisfy index < size()).
     * @return Const reference to the SequenceSample.
     */
    [[nodiscard]] const SequenceSample& operator[](std::size_t index) const noexcept;

    /**
     * @brief Gathers the requested samples and collates them into a PaddedBatch.
     * @param indices Non-empty span of zero-based sample indices in [0, size() - 1].
     * @param pad_id Token ID written to trailing input pad positions (must be >= 0).
     * @param ignore_index Target value written to trailing target pad positions.
     * @return Collated PaddedBatch for the selected indices.
     * @throws std::invalid_argument If indices is empty or pad_id < 0.
     * @throws std::out_of_range If any index >= size().
     */
    [[nodiscard]] PaddedBatch get_batch(std::span<const std::size_t> indices,
                                        std::int32_t pad_id = kPadTokenId,
                                        std::int32_t ignore_index = kPadTokenId) const;

private:
    std::vector<SequenceSample> samples_;
};

}  // namespace ai
