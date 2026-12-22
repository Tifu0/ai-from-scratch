#include "ai/cifar10.hpp"
#include "ai/data.hpp"
#include "grad_check.hpp"
#include "test_utils.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        path = std::filesystem::temp_directory_path() / "ai_from_scratch_cifar10_test";
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_binary(const std::filesystem::path& file_path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
    AI_CHECK_MSG(ofs.is_open(), "failed to create synthetic CIFAR-10 file");
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    AI_CHECK_MSG(ofs.good(), "failed to write synthetic CIFAR-10 file");
}

std::vector<std::uint8_t> make_synthetic_records(std::size_t count, std::uint8_t label_offset) {
    std::vector<std::uint8_t> buf;
    buf.reserve(count * ai::CIFAR10Loader::kRecordBytes);
    for (std::size_t n = 0; n < count; ++n) {
        buf.push_back(static_cast<std::uint8_t>((n + label_offset) % 10));
        // Distinct R, G, B planar channels: 1024 bytes each.
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t p = 0; p < 1024; ++p) {
                buf.push_back(static_cast<std::uint8_t>((n * 17 + c * 50 + p) % 256));
            }
        }
    }
    return buf;
}

void test_load_batch_planar_layout_and_scaling() {
    TempDir tmp;
    const auto batch_path = tmp.path / "data_batch_1.bin";
    const auto raw = make_synthetic_records(3, 2);
    write_binary(batch_path, raw);

    const ai::TensorDataset ds_norm = ai::CIFAR10Loader::load_batch(batch_path, true);
    AI_CHECK_MSG(ds_norm.size() == 3, "dataset size mismatch");
    AI_CHECK_MSG(ds_norm.sample_shape() == ai::TensorShape({3, 32, 32}),
                 "CIFAR-10 sample_shape must be (3, 32, 32)");
    AI_CHECK_MSG(ds_norm.inputs().shape() == ai::TensorShape({3, 3, 32, 32}),
                 "CIFAR-10 inputs shape must be (N, 3, 32, 32)");
    AI_CHECK_MSG(ds_norm.targets().shape() == ai::TensorShape({3}),
                 "CIFAR-10 targets shape must be (N)");

    for (std::size_t n = 0; n < 3; ++n) {
        AI_CHECK_MSG(ds_norm.targets().at({n}) == static_cast<std::int32_t>((n + 2) % 10),
                     "label mismatch");
        for (std::size_t c = 0; c < 3; ++c) {
            const float expected = static_cast<float>(raw[n * 3073 + 1 + c * 1024 + 5]) / 255.0f;
            AI_CHECK_MSG(ai::test::approx_equal(ds_norm.inputs().at({n, c, 0, 5}), expected, 1e-6f),
                         "normalized planar pixel mismatch");
        }
    }

    const ai::TensorDataset ds_raw = ai::CIFAR10Loader::load_batch(batch_path, false, 2);
    AI_CHECK_MSG(ds_raw.size() == 2, "max_samples cap mismatch");
    const float expected_raw = static_cast<float>(raw[1 + 2 * 1024 + 10]);
    AI_CHECK_MSG(ai::test::approx_equal(ds_raw.inputs().at({1, 2, 0, 10}),
                                        static_cast<float>(raw[3073 + 1 + 2 * 1024 + 10]),
                                        0.0f),
                 "unnormalized pixel mismatch");
    AI_CHECK_MSG(ai::test::approx_equal(ds_raw.inputs().at({0, 2, 0, 10}), expected_raw, 0.0f),
                 "unnormalized sample 0 mismatch");
}

void test_load_train_test_and_dataloader_integration() {
    TempDir tmp;
    for (int i = 1; i <= 5; ++i) {
        write_binary(tmp.path / ("data_batch_" + std::to_string(i) + ".bin"),
                     make_synthetic_records(2, static_cast<std::uint8_t>(i)));
    }
    write_binary(tmp.path / "test_batch.bin", make_synthetic_records(4, 0));

    const ai::TensorDataset train_ds = ai::CIFAR10Loader::load_train(tmp.path, true);
    AI_CHECK_MSG(train_ds.size() == 10, "load_train must concatenate 5 batches");
    const ai::TensorDataset train_cap = ai::CIFAR10Loader::load_train(tmp.path, true, 5);
    AI_CHECK_MSG(train_cap.size() == 5, "load_train max_samples cap mismatch");
    const ai::TensorDataset test_ds = ai::CIFAR10Loader::load_test(tmp.path, true);
    AI_CHECK_MSG(test_ds.size() == 4, "load_test size mismatch");

    ai::DataLoader loader(train_ds, 4, true, 123U, false);
    const ai::Batch b = loader.next();
    AI_CHECK_MSG(b.inputs.shape() == ai::TensorShape({4, 3, 32, 32}),
                 "DataLoader CIFAR-10 batch shape mismatch");
    AI_CHECK_MSG(b.targets.shape() == ai::TensorShape({4}),
                 "DataLoader CIFAR-10 target shape mismatch");
}

void test_corruption_and_error_handling() {
    TempDir tmp;
    const auto truncated = tmp.path / "truncated.bin";
    write_binary(truncated, std::vector<std::uint8_t>(3072, 0));
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batch(truncated)); },
        "truncated CIFAR-10 file must throw std::runtime_error");

    const auto trailing = tmp.path / "trailing.bin";
    write_binary(trailing, std::vector<std::uint8_t>(3074, 0));
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batch(trailing)); },
        "trailing byte CIFAR-10 file must throw std::runtime_error");

    const auto empty = tmp.path / "empty.bin";
    write_binary(empty, {});
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batch(empty)); },
        "empty CIFAR-10 file must throw std::runtime_error");

    const auto bad_label = tmp.path / "bad_label.bin";
    auto bad_buf = make_synthetic_records(2, 0);
    bad_buf[3073] = 10;  // Invalid class label even when max_samples = 1.
    write_binary(bad_label, bad_buf);
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batch(bad_label, true, 1)); },
        "invalid label must throw even when max_samples caps before it");

    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batch(bad_label, true, 0)); },
        "max_samples <= 0 must throw std::invalid_argument");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batch(tmp.path / "missing.bin")); },
        "missing file must throw std::runtime_error");
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batch(tmp.path)); },
        "directory path must throw std::runtime_error");
    ai::test::expect_throws<std::invalid_argument>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batches({})); },
        "empty batch_paths must throw std::invalid_argument");

    const auto valid_batch = tmp.path / "valid.bin";
    write_binary(valid_batch, make_synthetic_records(2, 1));
    const std::array<std::filesystem::path, 2> mixed_paths{valid_batch, trailing};
    ai::test::expect_throws<std::runtime_error>(
        [&]() { static_cast<void>(ai::CIFAR10Loader::load_batches(mixed_paths)); },
        "invalid second batch in load_batches must throw std::runtime_error");
}

}  // namespace

int main() {
    test_load_batch_planar_layout_and_scaling();
    test_load_train_test_and_dataloader_integration();
    test_corruption_and_error_handling();

    std::cout << "CIFAR10Loader tests passed.\n";
    return 0;
}
