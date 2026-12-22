#include "test_utils.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

class TempDirGuard {
public:
    TempDirGuard() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ =
            std::filesystem::temp_directory_path() / ("ai_cnn_e2e_test_" + std::to_string(stamp));
        std::filesystem::create_directories(path_);
    }

    ~TempDirGuard() noexcept {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
    TempDirGuard(TempDirGuard&&) = delete;
    TempDirGuard& operator=(TempDirGuard&&) = delete;

    const std::filesystem::path& path() const noexcept {
        return path_;
    }

    std::filesystem::path file(const std::string& name) const {
        return path_ / name;
    }

private:
    std::filesystem::path path_;
};

void write_be_u32(std::ofstream& out, std::uint32_t value) {
    const unsigned char bytes[4] = {
        static_cast<unsigned char>((value >> 24U) & 0xFFU),
        static_cast<unsigned char>((value >> 16U) & 0xFFU),
        static_cast<unsigned char>((value >> 8U) & 0xFFU),
        static_cast<unsigned char>(value & 0xFFU),
    };
    out.write(reinterpret_cast<const char*>(bytes), 4);
}

void write_idx_images(const std::filesystem::path& path,
                      std::uint32_t count,
                      std::uint32_t rows,
                      std::uint32_t cols,
                      const std::vector<std::uint8_t>& pixels) {
    AI_CHECK_MSG(pixels.size() == static_cast<std::size_t>(count) * rows * cols,
                 "Synthetic IDX image pixel size mismatch");
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "Failed to open synthetic IDX image file");
    write_be_u32(out, 0x00000803U);
    write_be_u32(out, count);
    write_be_u32(out, rows);
    write_be_u32(out, cols);
    out.write(reinterpret_cast<const char*>(pixels.data()),
              static_cast<std::streamsize>(pixels.size()));
    out.flush();
    AI_CHECK_MSG(out.good(), "Failed to flush synthetic IDX image file");
}

void write_idx_labels(const std::filesystem::path& path, const std::vector<std::uint8_t>& labels) {
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "Failed to open synthetic IDX label file");
    write_be_u32(out, 0x00000801U);
    write_be_u32(out, static_cast<std::uint32_t>(labels.size()));
    out.write(reinterpret_cast<const char*>(labels.data()),
              static_cast<std::streamsize>(labels.size()));
    out.flush();
    AI_CHECK_MSG(out.good(), "Failed to flush synthetic IDX label file");
}

void populate_synthetic_idx_dataset(const std::filesystem::path& dir,
                                    const std::vector<std::uint8_t>& train_labels,
                                    const std::vector<std::uint8_t>& test_labels) {
    constexpr std::size_t kH = 28U;
    constexpr std::size_t kW = 28U;
    auto make_pixels = [](const std::vector<std::uint8_t>& labels) {
        std::vector<std::uint8_t> px(labels.size() * kH * kW, 12U);
        for (std::size_t n = 0; n < labels.size(); ++n) {
            const std::uint8_t cls = labels[n];
            const std::size_t r0 = (cls == 0U) ? 2U : (cls == 1U ? 10U : 18U);
            const std::size_t c0 = (cls == 0U) ? 2U : (cls == 1U ? 10U : 18U);
            for (std::size_t r = r0; r < r0 + 8U; ++r) {
                for (std::size_t c = c0; c < c0 + 8U; ++c) {
                    px[(n * kH + r) * kW + c] = 240U;
                }
            }
        }
        return px;
    };

    write_idx_images(dir / "train-images-idx3-ubyte",
                     static_cast<std::uint32_t>(train_labels.size()),
                     static_cast<std::uint32_t>(kH),
                     static_cast<std::uint32_t>(kW),
                     make_pixels(train_labels));
    write_idx_labels(dir / "train-labels-idx1-ubyte", train_labels);

    write_idx_images(dir / "t10k-images-idx3-ubyte",
                     static_cast<std::uint32_t>(test_labels.size()),
                     static_cast<std::uint32_t>(kH),
                     static_cast<std::uint32_t>(kW),
                     make_pixels(test_labels));
    write_idx_labels(dir / "t10k-labels-idx1-ubyte", test_labels);
}

void write_cifar10_batch(const std::filesystem::path& path,
                         const std::vector<std::uint8_t>& labels) {
    constexpr std::size_t kC = 3U;
    constexpr std::size_t kH = 32U;
    constexpr std::size_t kW = 32U;
    constexpr std::size_t kPlane = kH * kW;
    constexpr std::size_t kRecord = 1U + kC * kPlane;

    std::vector<std::uint8_t> buf(labels.size() * kRecord, 10U);
    for (std::size_t n = 0; n < labels.size(); ++n) {
        const std::uint8_t cls = labels[n];
        const std::size_t base = n * kRecord;
        buf[base] = cls;
        const std::size_t ch = static_cast<std::size_t>(cls % 3U);
        const std::size_t offset = base + 1U + ch * kPlane;
        for (std::size_t i = 0; i < kPlane; ++i) {
            buf[offset + i] = static_cast<std::uint8_t>(210U + (cls % 2U) * 30U);
        }
    }

    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "Failed to open synthetic CIFAR-10 batch file");
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    AI_CHECK_MSG(out.good(), "Failed to flush synthetic CIFAR-10 batch file");
}

void populate_synthetic_cifar10_dataset(const std::filesystem::path& dir) {
    for (int i = 1; i <= 5; ++i) {
        write_cifar10_batch(dir / ("data_batch_" + std::to_string(i) + ".bin"), {0U, 1U, 2U});
    }
    write_cifar10_batch(dir / "test_batch.bin", {0U, 1U, 2U, 0U, 1U, 2U});
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return {};
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

struct ProcessResult {
    int exit_code{-1};
    std::string stdout_text;
    std::string stderr_text;
};

ProcessResult run_process(const std::filesystem::path& exe_path,
                          const std::vector<std::string>& args,
                          const std::filesystem::path& scratch_dir) {
    const std::filesystem::path out_file = scratch_dir / "stdout.txt";
    const std::filesystem::path err_file = scratch_dir / "stderr.txt";

#ifdef _WIN32
    auto quote_win_arg = [](const std::string& arg) {
        std::string quoted = "\"";
        for (const char ch : arg) {
            if (ch == '"') {
                quoted += "\\\"";
            } else {
                quoted += ch;
            }
        }
        quoted += '"';
        return quoted;
    };

    std::string cmdline = quote_win_arg(exe_path.string());
    for (const std::string& arg : args) {
        cmdline += ' ';
        cmdline += quote_win_arg(arg);
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_out = ::CreateFileA(out_file.string().c_str(),
                                 GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &sa,
                                 CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL,
                                 nullptr);
    HANDLE h_err = ::CreateFileA(err_file.string().c_str(),
                                 GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &sa,
                                 CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL,
                                 nullptr);
    AI_CHECK_MSG(h_out != INVALID_HANDLE_VALUE && h_err != INVALID_HANDLE_VALUE,
                 "Failed to create stdout/stderr capture files");

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = h_out;
    si.hStdError = h_err;
    si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');
    const BOOL ok = ::CreateProcessA(exe_path.string().c_str(),
                                     mutable_cmd.data(),
                                     nullptr,
                                     nullptr,
                                     TRUE,
                                     0,
                                     nullptr,
                                     nullptr,
                                     &si,
                                     &pi);
    ::CloseHandle(h_out);
    ::CloseHandle(h_err);
    AI_CHECK_MSG(ok == TRUE, "CreateProcessA failed for ai_cnn executable");

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hProcess);
    ::CloseHandle(pi.hThread);

    return ProcessResult{
        static_cast<int>(exit_code), read_text_file(out_file), read_text_file(err_file)};
#else
    const pid_t pid = ::fork();
    AI_CHECK_MSG(pid >= 0, "fork failed for ai_cnn executable");
    if (pid == 0) {
        FILE* fout = std::fopen(out_file.c_str(), "wb");
        FILE* ferr = std::fopen(err_file.c_str(), "wb");
        if (fout != nullptr) {
            ::dup2(::fileno(fout), STDOUT_FILENO);
            std::fclose(fout);
        }
        if (ferr != nullptr) {
            ::dup2(::fileno(ferr), STDERR_FILENO);
            std::fclose(ferr);
        }
        std::vector<std::string> argv_storage;
        argv_storage.reserve(args.size() + 1U);
        argv_storage.push_back(exe_path.string());
        for (const std::string& a : args) {
            argv_storage.push_back(a);
        }
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(argv_storage.size() + 1U);
        for (std::string& s : argv_storage) {
            argv_ptrs.push_back(s.data());
        }
        argv_ptrs.push_back(nullptr);
        ::execv(exe_path.c_str(), argv_ptrs.data());
        _exit(127);
    }

    int status = 0;
    ::waitpid(pid, &status, 0);
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return ProcessResult{code, read_text_file(out_file), read_text_file(err_file)};
#endif
}

double extract_last_train_loss(const std::string& stdout_text) {
    const std::string key = "Train Loss: ";
    const std::size_t pos = stdout_text.rfind(key);
    AI_CHECK_MSG(pos != std::string::npos, "Expected 'Train Loss: ' in ai_cnn output");
    const std::size_t start = pos + key.size();
    return std::stod(stdout_text.substr(start));
}

}  // namespace

int main(int argc, char* argv[]) {
    AI_CHECK_MSG(argc >= 2 && argv[1] != nullptr,
                 "test_cnn_e2e requires path to ai_cnn executable as argv[1]");
    const std::filesystem::path exe_path(argv[1]);
    AI_CHECK_MSG(std::filesystem::exists(exe_path), "ai_cnn executable path must exist");

    TempDirGuard tmp;

    // 1. --help exits 0 and prints CLI options.
    {
        const ProcessResult res = run_process(exe_path, {"--help"}, tmp.path());
        AI_CHECK_MSG(res.exit_code == 0, "ai_cnn --help must exit 0");
        AI_CHECK(res.stdout_text.find("--dataset") != std::string::npos);
        AI_CHECK(res.stdout_text.find("--arch") != std::string::npos);
        AI_CHECK(res.stdout_text.find("--scheduler") != std::string::npos);
        AI_CHECK(res.stdout_text.find("--save-checkpoint") != std::string::npos);
        AI_CHECK(res.stdout_text.find("--resume") != std::string::npos);
    }

    // 2. IDX 2-epoch train -> save-checkpoint -> resume (2 additional epochs) with loss drop.
    {
        const auto data_dir = tmp.file("idx_valid");
        const auto ckpt_path = tmp.file("idx_convnet.aicp");
        std::filesystem::create_directories(data_dir);
        populate_synthetic_idx_dataset(
            data_dir, {0U, 1U, 2U, 0U, 1U, 2U, 0U, 1U, 2U, 0U, 1U, 2U}, {0U, 1U, 2U, 0U, 1U, 2U});

        const ProcessResult run1 =
            run_process(exe_path,
                        {"--dataset",    "mnist",   "--data-dir",        data_dir.string(),
                         "--arch",       "convnet", "--optimizer",       "adamw",
                         "--lr",         "0.02",    "--scheduler",       "step",
                         "--batch-size", "6",       "--epochs",          "2",
                         "--seed",       "7",       "--save-checkpoint", ckpt_path.string()},
                        tmp.path());
        AI_CHECK_MSG(run1.exit_code == 0, "IDX run1 must exit 0");
        AI_CHECK(std::filesystem::exists(ckpt_path));
        AI_CHECK(run1.stdout_text.find("Num classes   : 3") != std::string::npos);
        AI_CHECK(run1.stdout_text.find("Final Test Evaluation") != std::string::npos);
        const double loss_after_run1 = extract_last_train_loss(run1.stdout_text);

        const ProcessResult run2 = run_process(exe_path,
                                               {"--dataset",
                                                "mnist",
                                                "--data-dir",
                                                data_dir.string(),
                                                "--arch",
                                                "convnet",
                                                "--optimizer",
                                                "adamw",
                                                "--lr",
                                                "0.02",
                                                "--scheduler",
                                                "step",
                                                "--batch-size",
                                                "6",
                                                "--epochs",
                                                "2",
                                                "--seed",
                                                "7",
                                                "--resume",
                                                ckpt_path.string(),
                                                "--save-checkpoint",
                                                ckpt_path.string()},
                                               tmp.path());
        AI_CHECK_MSG(run2.exit_code == 0, "IDX resume run2 must exit 0");
        AI_CHECK(run2.stdout_text.find("Epoch  3/4") != std::string::npos ||
                 run2.stdout_text.find("Epoch 3/4") != std::string::npos);
        AI_CHECK(run2.stdout_text.find("Final Test Evaluation") != std::string::npos);
        const double loss_after_run2 = extract_last_train_loss(run2.stdout_text);
        AI_CHECK_MSG(loss_after_run2 < loss_after_run1,
                     "Resumed IDX training must continue reducing train loss");

        // Mismatched architecture on --resume must fail before Epoch 1.
        const ProcessResult mismatch = run_process(exe_path,
                                                   {"--dataset",
                                                    "mnist",
                                                    "--data-dir",
                                                    data_dir.string(),
                                                    "--arch",
                                                    "lenet",
                                                    "--optimizer",
                                                    "adamw",
                                                    "--scheduler",
                                                    "step",
                                                    "--epochs",
                                                    "1",
                                                    "--resume",
                                                    ckpt_path.string()},
                                                   tmp.path());
        AI_CHECK_MSG(mismatch.exit_code == 1,
                     "Mismatched --arch on --resume must fail with exit 1");
        AI_CHECK(mismatch.stderr_text.find("Error:") != std::string::npos);
        AI_CHECK(mismatch.stdout_text.find("Epoch") == std::string::npos);
    }

    // 3. CIFAR-10 synthetic 2-epoch train -> save-checkpoint -> resume with --augment & StepLR.
    {
        const auto c10_dir = tmp.file("cifar10_valid");
        const auto ckpt_path = tmp.file("c10_resnet.aicp");
        std::filesystem::create_directories(c10_dir);
        populate_synthetic_cifar10_dataset(c10_dir);

        const ProcessResult run1 = run_process(exe_path,
                                               {"--dataset",
                                                "cifar10",
                                                "--data-dir",
                                                c10_dir.string(),
                                                "--arch",
                                                "mini_resnet",
                                                "--optimizer",
                                                "adamw",
                                                "--lr",
                                                "0.02",
                                                "--scheduler",
                                                "step",
                                                "--augment",
                                                "--batch-size",
                                                "5",
                                                "--epochs",
                                                "2",
                                                "--seed",
                                                "11",
                                                "--save-checkpoint",
                                                ckpt_path.string()},
                                               tmp.path());
        AI_CHECK_MSG(run1.exit_code == 0, "CIFAR-10 run1 must exit 0");
        AI_CHECK(std::filesystem::exists(ckpt_path));
        AI_CHECK(run1.stdout_text.find("Num classes   : 10") != std::string::npos);
        AI_CHECK(run1.stdout_text.find("Final Test Evaluation") != std::string::npos);

        const ProcessResult run2 = run_process(exe_path,
                                               {"--dataset",
                                                "cifar10",
                                                "--data-dir",
                                                c10_dir.string(),
                                                "--arch",
                                                "mini_resnet",
                                                "--optimizer",
                                                "adamw",
                                                "--lr",
                                                "0.02",
                                                "--scheduler",
                                                "step",
                                                "--augment",
                                                "--batch-size",
                                                "5",
                                                "--epochs",
                                                "2",
                                                "--seed",
                                                "11",
                                                "--resume",
                                                ckpt_path.string()},
                                               tmp.path());
        AI_CHECK_MSG(run2.exit_code == 0, "CIFAR-10 resume run2 must exit 0");
        AI_CHECK(run2.stdout_text.find("Final Test Evaluation") != std::string::npos);
    }

    // 4. Exhausted CosineAnnealingLR on --resume must emit warning on stderr.
    {
        const auto data_dir = tmp.file("idx_cosine");
        const auto ckpt_path = tmp.file("idx_cos.aicp");
        std::filesystem::create_directories(data_dir);
        populate_synthetic_idx_dataset(data_dir, {0U, 1U, 0U, 1U, 0U, 1U}, {0U, 1U, 0U, 1U});

        const ProcessResult run1 = run_process(exe_path,
                                               {"--dataset",
                                                "mnist",
                                                "--data-dir",
                                                data_dir.string(),
                                                "--arch",
                                                "lenet",
                                                "--scheduler",
                                                "cosine",
                                                "--lr",
                                                "0.01",
                                                "--batch-size",
                                                "3",
                                                "--epochs",
                                                "2",
                                                "--seed",
                                                "5",
                                                "--save-checkpoint",
                                                ckpt_path.string()},
                                               tmp.path());
        AI_CHECK_MSG(run1.exit_code == 0, "Cosine run1 must exit 0");

        const ProcessResult run2 = run_process(exe_path,
                                               {"--dataset",
                                                "mnist",
                                                "--data-dir",
                                                data_dir.string(),
                                                "--arch",
                                                "lenet",
                                                "--scheduler",
                                                "cosine",
                                                "--lr",
                                                "0.01",
                                                "--batch-size",
                                                "3",
                                                "--epochs",
                                                "1",
                                                "--seed",
                                                "5",
                                                "--resume",
                                                ckpt_path.string()},
                                               tmp.path());
        AI_CHECK_MSG(run2.exit_code == 0, "Exhausted cosine resume must still exit 0");
        AI_CHECK_MSG(run2.stderr_text.find("Warning:") != std::string::npos &&
                         run2.stderr_text.find("CosineAnnealingLR") != std::string::npos,
                     "Resuming an exhausted CosineAnnealingLR must warn on stderr");
    }

    // 5. Unseen class in IDX test set must fail before Epoch 1.
    {
        const auto data_dir = tmp.file("idx_unseen");
        std::filesystem::create_directories(data_dir);
        populate_synthetic_idx_dataset(data_dir, {0U, 1U, 0U, 1U}, {0U, 1U, 2U});

        const ProcessResult res = run_process(exe_path,
                                              {"--dataset",
                                               "mnist",
                                               "--data-dir",
                                               data_dir.string(),
                                               "--arch",
                                               "convnet",
                                               "--batch-size",
                                               "2",
                                               "--epochs",
                                               "1"},
                                              tmp.path());
        AI_CHECK_MSG(res.exit_code == 1, "Unseen test class must fail with exit 1");
        AI_CHECK(res.stderr_text.find("Error:") != std::string::npos);
        AI_CHECK(res.stdout_text.find("Epoch") == std::string::npos);
    }

    std::cout << "CNN E2E tests passed.\n";
    return 0;
}
