/**
 * @file sequence_task_data.cpp
 * @brief Implementation of shared synthetic sequence generators, TSV loader, and batch helpers.
 */

#include "sequence_task_data.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ai::models {
namespace {

constexpr std::size_t kMaxAddOperandDigits = 9;
constexpr std::size_t kBudgetMultiplier = 64;
constexpr std::size_t kMinSamplingBudget = 256;
constexpr std::size_t kReservedTokenCount = 4;

struct RawPair {
    std::string src;
    std::string tgt;
    std::int32_t label{0};
};

[[nodiscard]] bool is_valid_generation_task(TaskType task) noexcept {
    return task == TaskType::Reverse || task == TaskType::Sort || task == TaskType::Add;
}

[[nodiscard]] bool is_valid_mode(ModelMode mode) noexcept {
    return mode == ModelMode::Seq2Seq || mode == ModelMode::Classify;
}

[[nodiscard]] std::size_t compute_sampling_budget(std::size_t total_samples) noexcept {
    if (total_samples > std::numeric_limits<std::size_t>::max() / kBudgetMultiplier) {
        return std::numeric_limits<std::size_t>::max();
    }
    return std::max<std::size_t>(total_samples * kBudgetMultiplier, kMinSamplingBudget);
}

[[nodiscard]] std::uint64_t pow10_u64(std::size_t exponent) noexcept {
    std::uint64_t result = 1ULL;
    for (std::size_t i = 0; i < exponent; ++i) {
        result *= 10ULL;
    }
    return result;
}

[[nodiscard]] char random_digit(std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(0, 9);
    return static_cast<char>('0' + dist(rng));
}

[[nodiscard]] std::string random_digit_string(std::mt19937& rng, std::size_t length) {
    std::string out(length, '0');
    for (std::size_t i = 0; i < length; ++i) {
        out[i] = random_digit(rng);
    }
    return out;
}

[[nodiscard]] std::uint64_t random_uint_with_digits(std::mt19937& rng, std::size_t num_digits) {
    if (num_digits <= 1) {
        std::uniform_int_distribution<std::uint64_t> dist(0ULL, 9ULL);
        return dist(rng);
    }
    const std::uint64_t low = pow10_u64(num_digits - 1);
    const std::uint64_t high = (low * 10ULL) - 1ULL;
    std::uniform_int_distribution<std::uint64_t> dist(low, high);
    return dist(rng);
}

[[nodiscard]] bool is_palindrome(std::string_view text) noexcept {
    std::size_t left = 0;
    std::size_t right = text.size();
    while (left + 1 < right) {
        --right;
        if (text[left] != text[right]) {
            return false;
        }
        ++left;
    }
    return true;
}

template <typename T>
void fisher_yates_shuffle(std::vector<T>& items, std::mt19937& rng) {
    if (items.size() <= 1) {
        return;
    }
    for (std::size_t i = items.size() - 1; i > 0; --i) {
        std::uniform_int_distribution<std::size_t> dist(0, i);
        const std::size_t j = dist(rng);
        std::swap(items[i], items[j]);
    }
}

[[nodiscard]] RawPair sample_seq2seq_pair(TaskType task,
                                          std::size_t min_len,
                                          std::size_t max_len,
                                          std::size_t max_operand_len,
                                          std::mt19937& rng) {
    RawPair pair;
    if (task == TaskType::Reverse) {
        std::uniform_int_distribution<std::size_t> len_dist(min_len, max_len);
        const std::size_t len = len_dist(rng);
        pair.src = random_digit_string(rng, len);
        pair.tgt = pair.src;
        std::reverse(pair.tgt.begin(), pair.tgt.end());
        return pair;
    }
    if (task == TaskType::Sort) {
        std::uniform_int_distribution<std::size_t> len_dist(min_len, max_len);
        const std::size_t len = len_dist(rng);
        pair.src = random_digit_string(rng, len);
        pair.tgt = pair.src;
        std::sort(pair.tgt.begin(), pair.tgt.end());
        return pair;
    }
    // TaskType::Add
    std::uniform_int_distribution<std::size_t> op_len_dist(1, max_operand_len);
    const std::uint64_t a = random_uint_with_digits(rng, op_len_dist(rng));
    const std::uint64_t b = random_uint_with_digits(rng, op_len_dist(rng));
    pair.src = std::to_string(a);
    pair.src.push_back('+');
    pair.src.append(std::to_string(b));
    pair.tgt = std::to_string(a + b);
    return pair;
}

[[nodiscard]] bool try_sample_classify_pair(TaskType task,
                                            std::size_t min_len,
                                            std::size_t max_len,
                                            std::size_t max_operand_len,
                                            std::int32_t target_label,
                                            std::mt19937& rng,
                                            RawPair& out_pair) {
    if (task == TaskType::Reverse) {
        if (target_label == 1) {
            std::uniform_int_distribution<std::size_t> len_dist(min_len, max_len);
            const std::size_t len = len_dist(rng);
            std::string candidate(len, '0');
            const std::size_t half = (len + 1) / 2;
            for (std::size_t i = 0; i < half; ++i) {
                const char digit = random_digit(rng);
                candidate[i] = digit;
                candidate[len - 1 - i] = digit;
            }
            out_pair.src = std::move(candidate);
            out_pair.tgt.clear();
            out_pair.label = 1;
            return true;
        }
        const std::size_t non_pal_min = std::max<std::size_t>(2, min_len);
        std::uniform_int_distribution<std::size_t> len_dist(non_pal_min, max_len);
        std::string candidate = random_digit_string(rng, len_dist(rng));
        if (is_palindrome(candidate)) {
            return false;
        }
        out_pair.src = std::move(candidate);
        out_pair.tgt.clear();
        out_pair.label = 0;
        return true;
    }

    if (task == TaskType::Sort) {
        if (target_label == 1) {
            std::uniform_int_distribution<std::size_t> len_dist(min_len, max_len);
            std::string candidate = random_digit_string(rng, len_dist(rng));
            std::sort(candidate.begin(), candidate.end());
            out_pair.src = std::move(candidate);
            out_pair.tgt.clear();
            out_pair.label = 1;
            return true;
        }
        const std::size_t unsorted_min = std::max<std::size_t>(2, min_len);
        std::uniform_int_distribution<std::size_t> len_dist(unsorted_min, max_len);
        std::string candidate = random_digit_string(rng, len_dist(rng));
        if (std::is_sorted(candidate.begin(), candidate.end())) {
            return false;
        }
        out_pair.src = std::move(candidate);
        out_pair.tgt.clear();
        out_pair.label = 0;
        return true;
    }

    // TaskType::Add: label 1 = odd sum, label 0 = even sum.
    std::uniform_int_distribution<std::size_t> op_len_dist(1, max_operand_len);
    const std::uint64_t a = random_uint_with_digits(rng, op_len_dist(rng));
    std::uint64_t b = random_uint_with_digits(rng, op_len_dist(rng));
    if (((a + b) & 1ULL) != static_cast<std::uint64_t>(target_label)) {
        b ^= 1ULL;
    }
    out_pair.src = std::to_string(a);
    out_pair.src.push_back('+');
    out_pair.src.append(std::to_string(b));
    out_pair.tgt.clear();
    out_pair.label = target_label;
    return true;
}

[[nodiscard]] ai::SequenceDataset encode_split(const std::vector<RawPair>& pairs,
                                               const ai::CharTokenizer& tokenizer,
                                               ModelMode mode,
                                               std::size_t& max_target_len) {
    std::vector<ai::SequenceSample> samples;
    samples.reserve(pairs.size());
    for (const RawPair& pair : pairs) {
        ai::SequenceSample sample;
        if (mode == ModelMode::Seq2Seq) {
            sample.input = tokenizer.encode(pair.src, false, true);
            sample.target = tokenizer.encode(pair.tgt, true, true);
            max_target_len = std::max(max_target_len, pair.tgt.size());
        } else {
            sample.input = tokenizer.encode(pair.src, false, false);
            sample.target = {pair.label};
        }
        samples.push_back(std::move(sample));
    }
    return ai::SequenceDataset(std::move(samples));
}

[[nodiscard]] TaskSplits finalize_splits(const std::vector<RawPair>& train_pairs,
                                         const std::vector<RawPair>& val_pairs,
                                         const std::vector<RawPair>& test_pairs,
                                         ModelMode mode,
                                         Eigen::Index num_classes) {
    std::vector<std::string> corpus;
    corpus.reserve(mode == ModelMode::Seq2Seq ? train_pairs.size() * 2 : train_pairs.size());
    for (const RawPair& pair : train_pairs) {
        corpus.push_back(pair.src);
        if (mode == ModelMode::Seq2Seq) {
            corpus.push_back(pair.tgt);
        }
    }

    ai::CharTokenizer tokenizer(corpus);
    std::size_t max_target_len = 0;
    ai::SequenceDataset train_ds = encode_split(train_pairs, tokenizer, mode, max_target_len);
    ai::SequenceDataset val_ds = encode_split(val_pairs, tokenizer, mode, max_target_len);
    ai::SequenceDataset test_ds = encode_split(test_pairs, tokenizer, mode, max_target_len);

    return TaskSplits{
        std::move(train_ds),
        std::move(val_ds),
        std::move(test_ds),
        std::move(tokenizer),
        mode == ModelMode::Classify ? num_classes : Eigen::Index{0},
        mode == ModelMode::Seq2Seq ? max_target_len : std::size_t{0},
    };
}

}  // namespace

std::string_view to_string(TaskType task) noexcept {
    switch (task) {
        case TaskType::Reverse:
            return "reverse";
        case TaskType::Sort:
            return "sort";
        case TaskType::Add:
            return "add";
        case TaskType::File:
            return "file";
    }
    return "unknown";
}

std::string_view to_string(ModelMode mode) noexcept {
    switch (mode) {
        case ModelMode::Seq2Seq:
            return "seq2seq";
        case ModelMode::Classify:
            return "classify";
    }
    return "unknown";
}

TaskSplits generate_task_data(TaskType task,
                              ModelMode mode,
                              std::size_t num_train,
                              std::size_t num_val,
                              std::size_t num_test,
                              std::uint32_t seed,
                              std::size_t min_len,
                              std::size_t max_len) {
    if (!is_valid_generation_task(task)) {
        throw std::invalid_argument("generate_task_data requires task to be Reverse, Sort, or Add");
    }
    if (!is_valid_mode(mode)) {
        throw std::invalid_argument("generate_task_data received an invalid ModelMode");
    }
    if (num_train == 0 || num_val == 0 || num_test == 0) {
        throw std::invalid_argument("generate_task_data requires all split sizes to be > 0");
    }
    if (min_len == 0 || min_len > max_len) {
        throw std::invalid_argument("generate_task_data requires 1 <= min_len <= max_len");
    }
    if (mode == ModelMode::Classify && (task == TaskType::Reverse || task == TaskType::Sort) &&
        min_len == 1 && max_len == 1) {
        throw std::invalid_argument(
            "generate_task_data cannot produce negative Reverse/Sort classify samples with "
            "length fixed at 1");
    }
    if (num_train > std::numeric_limits<std::size_t>::max() - num_val ||
        num_train + num_val > std::numeric_limits<std::size_t>::max() - num_test) {
        throw std::invalid_argument("generate_task_data total split size overflows size_t");
    }

    const std::size_t total_samples = num_train + num_val + num_test;
    const std::size_t max_attempts = compute_sampling_budget(total_samples);
    const std::size_t max_operand_len =
        std::min<std::size_t>(std::max<std::size_t>(1, max_len / 2), kMaxAddOperandDigits);

    std::mt19937 rng(seed);
    std::unordered_set<std::string> seen;
    seen.reserve(total_samples);

    std::size_t attempts = 0;
    auto next_attempt = [&]() {
        if (attempts >= max_attempts) {
            throw std::invalid_argument(
                "generate_task_data could not collect enough unique samples within the "
                "sampling budget");
        }
        ++attempts;
    };

    auto collect_split = [&](std::size_t count) {
        std::vector<RawPair> pairs;
        pairs.reserve(count);
        if (mode == ModelMode::Seq2Seq) {
            while (pairs.size() < count) {
                next_attempt();
                RawPair candidate =
                    sample_seq2seq_pair(task, min_len, max_len, max_operand_len, rng);
                if (seen.insert(candidate.src).second) {
                    pairs.push_back(std::move(candidate));
                }
            }
            return pairs;
        }

        const std::size_t n1 = count / 2;
        const std::size_t n0 = count - n1;
        auto collect_label = [&](std::int32_t label, std::size_t target_count) {
            std::size_t collected = 0;
            while (collected < target_count) {
                next_attempt();
                RawPair candidate;
                if (!try_sample_classify_pair(
                        task, min_len, max_len, max_operand_len, label, rng, candidate)) {
                    continue;
                }
                if (seen.insert(candidate.src).second) {
                    pairs.push_back(std::move(candidate));
                    ++collected;
                }
            }
        };
        collect_label(1, n1);
        collect_label(0, n0);
        fisher_yates_shuffle(pairs, rng);
        return pairs;
    };

    std::vector<RawPair> train_pairs = collect_split(num_train);
    std::vector<RawPair> val_pairs = collect_split(num_val);
    std::vector<RawPair> test_pairs = collect_split(num_test);

    return finalize_splits(train_pairs, val_pairs, test_pairs, mode, Eigen::Index{2});
}

TaskSplits load_tsv_task_data(const std::filesystem::path& path,
                              ModelMode mode,
                              std::uint32_t seed) {
    if (!is_valid_mode(mode)) {
        throw std::invalid_argument("load_tsv_task_data received an invalid ModelMode");
    }
    if (path.empty()) {
        throw std::invalid_argument("load_tsv_task_data path must not be empty");
    }

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("load_tsv_task_data failed to open file: " + path.string());
    }

    std::vector<RawPair> records;
    std::string line;
    std::size_t line_no = 0;
    while (std::getline(file, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }

        const std::size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            throw std::invalid_argument("load_tsv_task_data missing tab separator on line " +
                                        std::to_string(line_no));
        }
        if (line.find('\t', tab + 1) != std::string::npos) {
            throw std::invalid_argument("load_tsv_task_data found extra tab separator on line " +
                                        std::to_string(line_no));
        }

        std::string src = line.substr(0, tab);
        std::string tgt = line.substr(tab + 1);
        if (src.empty() || tgt.empty()) {
            throw std::invalid_argument("load_tsv_task_data found empty field on line " +
                                        std::to_string(line_no));
        }

        RawPair record;
        record.src = std::move(src);
        if (mode == ModelMode::Classify) {
            std::int32_t label = 0;
            const char* begin = tgt.data();
            const char* end = begin + tgt.size();
            const auto [ptr, ec] = std::from_chars(begin, end, label);
            if (ec != std::errc{} || ptr != end || label < 0) {
                throw std::invalid_argument(
                    "load_tsv_task_data invalid non-negative integer label on line " +
                    std::to_string(line_no));
            }
            record.label = label;
        } else {
            record.tgt = std::move(tgt);
        }
        records.push_back(std::move(record));
    }

    if (file.bad()) {
        throw std::runtime_error("load_tsv_task_data read error on file: " + path.string());
    }
    if (records.size() < 3) {
        throw std::invalid_argument(
            "load_tsv_task_data requires at least 3 valid lines to form train/val/test splits");
    }

    std::mt19937 rng(seed);
    fisher_yates_shuffle(records, rng);

    const std::size_t n = records.size();
    const std::size_t n_val = std::max<std::size_t>(1, n / 10);
    const std::size_t n_test = std::max<std::size_t>(1, n / 10);
    const std::size_t n_train = n - n_val - n_test;

    std::vector<RawPair> train_pairs(records.begin(),
                                     records.begin() + static_cast<std::ptrdiff_t>(n_train));
    std::vector<RawPair> val_pairs(records.begin() + static_cast<std::ptrdiff_t>(n_train),
                                   records.begin() + static_cast<std::ptrdiff_t>(n_train + n_val));
    std::vector<RawPair> test_pairs(records.begin() + static_cast<std::ptrdiff_t>(n_train + n_val),
                                    records.end());

    Eigen::Index num_classes = 0;
    if (mode == ModelMode::Classify) {
        std::int32_t max_train_label = 0;
        for (const RawPair& pair : train_pairs) {
            max_train_label = std::max(max_train_label, pair.label);
        }
        if (max_train_label == std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument("load_tsv_task_data training label overflows num_classes");
        }
        num_classes = static_cast<Eigen::Index>(max_train_label) + 1;

        auto validate_labels = [num_classes](const std::vector<RawPair>& split,
                                             std::string_view split_name) {
            for (const RawPair& pair : split) {
                if (pair.label < 0 || static_cast<Eigen::Index>(pair.label) >= num_classes) {
                    throw std::invalid_argument(
                        "load_tsv_task_data label out of range [0, num_classes - 1] in " +
                        std::string(split_name) + " split");
                }
            }
        };
        validate_labels(val_pairs, "val");
        validate_labels(test_pairs, "test");
    }

    return finalize_splits(train_pairs, val_pairs, test_pairs, mode, num_classes);
}

std::string encode_vocab_bytes_hex(const ai::CharTokenizer& tokenizer) {
    static constexpr char kHexDigits[] = "0123456789abcdef";
    const std::size_t vocab_size = tokenizer.vocab_size();
    if (vocab_size <= kReservedTokenCount) {
        return {};
    }

    std::string hex;
    hex.reserve((vocab_size - kReservedTokenCount) * 2);
    for (std::size_t i = kReservedTokenCount; i < vocab_size; ++i) {
        if (i > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument(
                "encode_vocab_bytes_hex tokenizer vocabulary index exceeds int32_t");
        }
        const std::string_view token = tokenizer.id_to_token(static_cast<std::int32_t>(i));
        if (token.size() != 1) {
            throw std::invalid_argument(
                "encode_vocab_bytes_hex expected single-byte vocabulary entries");
        }
        const auto byte = static_cast<unsigned int>(static_cast<unsigned char>(token[0]));
        hex.push_back(kHexDigits[(byte >> 4U) & 0x0FU]);
        hex.push_back(kHexDigits[byte & 0x0FU]);
    }
    return hex;
}

DecoderBatchTensors split_decoder_targets(const ai::PaddedBatch& batch) {
    if (batch.targets.rank() != 2 || batch.target_padding_mask.rank() != 2) {
        throw std::invalid_argument(
            "split_decoder_targets requires rank-2 targets and target_padding_mask");
    }
    if (batch.targets.shape() != batch.target_padding_mask.shape()) {
        throw std::invalid_argument(
            "split_decoder_targets requires targets and target_padding_mask shapes to match");
    }
    if (batch.targets.empty()) {
        throw std::invalid_argument("split_decoder_targets requires non-empty batch tensors");
    }
    const std::size_t t_tgt = batch.targets.dim(1);
    if (t_tgt < 2) {
        throw std::invalid_argument("split_decoder_targets requires target sequence length >= 2");
    }

    return DecoderBatchTensors{
        batch.targets.slice(1, 0, t_tgt - 1).contiguous(),
        batch.targets.slice(1, 1, t_tgt).contiguous(),
        batch.target_padding_mask.slice(1, 1, t_tgt).contiguous(),
    };
}

}  // namespace ai::models
