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
        path_ = std::filesystem::temp_directory_path() /
                ("ai_mlp_e2e_test_" + std::to_string(stamp));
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
        static_cast<unsigned char>((value >> 24) & 0xFFu),
        static_cast<unsigned char>((value >> 16) & 0xFFu),
        static_cast<unsigned char>((value >> 8) & 0xFFu),
        static_cast<unsigned char>(value & 0xFFu),
    };
    out.write(reinterpret_cast<const char*>(bytes), 4);
}

void write_idx_images(const std::filesystem::path& path,
                      std::uint32_t count,
                      std::uint32_t rows,
                      std::uint32_t cols,
                      const std::vector<std::uint8_t>& pixels) {
    AI_CHECK_MSG(pixels.size() == static_cast<std::size_t>(count) * rows * cols,
                 "Synthetic image pixel size mismatch");
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "Failed to open synthetic IDX image file");
    write_be_u32(out, 0x00000803u);
    write_be_u32(out, count);
    write_be_u32(out, rows);
    write_be_u32(out, cols);
    out.write(reinterpret_cast<const char*>(pixels.data()),
              static_cast<std::streamsize>(pixels.size()));
    out.flush();
    AI_CHECK_MSG(out.good(), "Failed to flush synthetic IDX image file");
}

void write_idx_labels(const std::filesystem::path& path,
                      const std::vector<std::uint8_t>& labels) {
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "Failed to open synthetic IDX label file");
    write_be_u32(out, 0x00000801u);
    write_be_u32(out, static_cast<std::uint32_t>(labels.size()));
    out.write(reinterpret_cast<const char*>(labels.data()),
              static_cast<std::streamsize>(labels.size()));
    out.flush();
    AI_CHECK_MSG(out.good(), "Failed to flush synthetic IDX label file");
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
    AI_CHECK_MSG(ok == TRUE, "CreateProcessA failed for ai_mlp executable");

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hProcess);
    ::CloseHandle(pi.hThread);

    return ProcessResult{static_cast<int>(exit_code),
                         read_text_file(out_file),
                         read_text_file(err_file)};
#else
    const pid_t pid = ::fork();
    AI_CHECK_MSG(pid >= 0, "fork failed for ai_mlp executable");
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
        argv_storage.reserve(args.size() + 1);
        argv_storage.push_back(exe_path.string());
        for (const std::string& a : args) {
            argv_storage.push_back(a);
        }
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(argv_storage.size() + 1);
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

void populate_synthetic_dataset(const std::filesystem::path& dir,
                                const std::vector<std::uint8_t>& train_labels,
                                const std::vector<std::uint8_t>& test_labels) {
    // 2x2 synthetic images (4 features) with distinct patterns per class.
    auto make_pixels = [](const std::vector<std::uint8_t>& labels) {
        std::vector<std::uint8_t> px;
        px.reserve(labels.size() * 4);
        for (const std::uint8_t cls : labels) {
            const std::uint8_t hi = 240u;
            const std::uint8_t lo = 10u;
            px.push_back((cls == 0u) ? hi : lo);
            px.push_back((cls == 1u) ? hi : lo);
            px.push_back((cls == 2u) ? hi : lo);
            px.push_back(static_cast<std::uint8_t>(20u + cls * 40u));
        }
        return px;
    };

    write_idx_images(dir / "train-images-idx3-ubyte",
                     static_cast<std::uint32_t>(train_labels.size()),
                     2u,
                     2u,
                     make_pixels(train_labels));
    write_idx_labels(dir / "train-labels-idx1-ubyte", train_labels);

    write_idx_images(dir / "t10k-images-idx3-ubyte",
                     static_cast<std::uint32_t>(test_labels.size()),
                     2u,
                     2u,
                     make_pixels(test_labels));
    write_idx_labels(dir / "t10k-labels-idx1-ubyte", test_labels);
}

}  // namespace

int main(int argc, char* argv[]) {
    AI_CHECK_MSG(argc >= 2 && argv[1] != nullptr,
                 "test_mlp_e2e requires path to ai_mlp executable as argv[1]");
    const std::filesystem::path exe_path(argv[1]);
    AI_CHECK_MSG(std::filesystem::exists(exe_path), "ai_mlp executable path must exist");

    TempDirGuard tmp;

    // 1. --help exits 0 and prints usage options.
    {
        const ProcessResult res = run_process(exe_path, {"--help"}, tmp.path());
        AI_CHECK_MSG(res.exit_code == 0, "ai_mlp --help must exit with code 0");
        AI_CHECK_MSG(res.stdout_text.find("--hidden") != std::string::npos &&
                         res.stdout_text.find("--optimizer") != std::string::npos,
                     "ai_mlp --help must print CLI option reference");
    }

    // 2. Synthetic IDX training + test evaluation succeeds with inferred num_classes=3.
    {
        const auto data_dir = tmp.file("valid_run");
        std::filesystem::create_directories(data_dir);
        populate_synthetic_dataset(
            data_dir,
            {0u, 1u, 2u, 0u, 1u, 2u, 0u, 1u, 2u, 0u, 1u, 2u},
            {0u, 1u, 2u, 0u, 1u, 2u});

        const ProcessResult res = run_process(
            exe_path,
            {"--data-dir", data_dir.string(), "--hidden", "8", "--epochs", "2", "--batch-size", "4",
             "--seed", "7"},
            tmp.path());
        AI_CHECK_MSG(res.exit_code == 0, "ai_mlp synthetic IDX run must exit with code 0");
        AI_CHECK_MSG(res.stdout_text.find("Num classes   : 3") != std::string::npos,
                     "ai_mlp must infer Num classes = 3 from training labels");
        AI_CHECK_MSG(res.stdout_text.find("Final Test Evaluation") != std::string::npos,
                     "ai_mlp must print Final Test Evaluation");
    }

    // 3. Unseen class in test set when --num-classes is omitted must fail BEFORE Epoch 1 (AUD-023).
    {
        const auto data_dir = tmp.file("unseen_test_class");
        std::filesystem::create_directories(data_dir);
        populate_synthetic_dataset(
            data_dir,
            {0u, 1u, 0u, 1u, 0u, 1u},
            {0u, 1u, 2u});

        const ProcessResult res = run_process(
            exe_path,
            {"--data-dir", data_dir.string(), "--hidden", "8", "--epochs", "2", "--batch-size", "3"},
            tmp.path());
        AI_CHECK_MSG(res.exit_code == 1,
                     "ai_mlp must fail with exit 1 when test contains unseen class under inferred num_classes");
        AI_CHECK_MSG(res.stderr_text.find("Error:") != std::string::npos,
                     "ai_mlp unseen test class failure must report Error: on stderr");
        AI_CHECK_MSG(res.stdout_text.find("Epoch") == std::string::npos,
                     "ai_mlp must fail before starting Epoch 1 when test labels exceed inferred num_classes");
    }

    // 4. Insufficient explicit --num-classes must fail BEFORE Epoch 1 (AUD-023).
    {
        const auto data_dir = tmp.file("insufficient_num_classes");
        std::filesystem::create_directories(data_dir);
        populate_synthetic_dataset(
            data_dir,
            {0u, 1u, 2u, 0u, 1u, 2u},
            {0u, 1u, 2u});

        const ProcessResult res = run_process(
            exe_path,
            {"--data-dir", data_dir.string(), "--num-classes", "2", "--hidden", "8", "--epochs", "2",
             "--batch-size", "3"},
            tmp.path());
        AI_CHECK_MSG(res.exit_code == 1,
                     "ai_mlp must fail with exit 1 when --num-classes is smaller than dataset labels");
        AI_CHECK_MSG(res.stderr_text.find("Error:") != std::string::npos,
                     "ai_mlp insufficient --num-classes failure must report Error: on stderr");
        AI_CHECK_MSG(res.stdout_text.find("Epoch") == std::string::npos,
                     "ai_mlp must fail before starting Epoch 1 when --num-classes is insufficient");
    }

    // 5. Explicit --num-classes covering unseen test class succeeds cleanly.
    {
        const auto data_dir = tmp.file("explicit_num_classes");
        std::filesystem::create_directories(data_dir);
        populate_synthetic_dataset(
            data_dir,
            {0u, 1u, 0u, 1u, 0u, 1u},
            {0u, 1u, 2u});

        const ProcessResult res = run_process(
            exe_path,
            {"--data-dir", data_dir.string(), "--num-classes", "3", "--hidden", "8", "--epochs", "1",
             "--batch-size", "3"},
            tmp.path());
        AI_CHECK_MSG(res.exit_code == 0,
                     "ai_mlp with explicit --num-classes covering test labels must succeed");
        AI_CHECK_MSG(res.stdout_text.find("Num classes   : 3") != std::string::npos,
                     "ai_mlp must report explicit Num classes = 3");
    }

    std::cout << "MLP E2E tests passed.\n";
    return 0;
}
