#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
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
    AI_CHECK_MSG(ok == TRUE, "CreateProcessA failed for ai_transformer executable");

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hProcess);
    ::CloseHandle(pi.hThread);

    return ProcessResult{
        static_cast<int>(exit_code), read_text_file(out_file), read_text_file(err_file)};
#else
    const pid_t pid = ::fork();
    AI_CHECK_MSG(pid >= 0, "fork failed for ai_transformer executable");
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
    const int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128;
    return ProcessResult{exit_code, read_text_file(out_file), read_text_file(err_file)};
#endif
}

std::string extract_epoch_metrics(const std::string& stdout_text, int epoch) {
    const std::string prefix = "Epoch " + std::to_string(epoch) + " |";
    const std::size_t start = stdout_text.find(prefix);
    AI_CHECK_MSG(start != std::string::npos, prefix.c_str());
    const std::size_t end = stdout_text.find('\n', start);
    const std::string line = (end == std::string::npos) ? stdout_text.substr(start)
                                                        : stdout_text.substr(start, end - start);
    const std::size_t lr_pos = line.find(" | lr=");
    AI_CHECK_MSG(lr_pos != std::string::npos, line.c_str());
    const std::size_t tok_pos = line.find(" | ", lr_pos + 6U);
    return (tok_pos == std::string::npos) ? line : line.substr(0U, tok_pos);
}

void write_text_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary);
    AI_CHECK_MSG(out.is_open(), "Failed to write temporary TSV file");
    out << content;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        AI_CHECK_MSG(argc >= 2 && argv[1] != nullptr,
                     "test_transformer_e2e expects path to ai_transformer");
        const std::filesystem::path exe_path(argv[1]);
        ai::test::TempDirGuard tmp("transformer_e2e");

        // 1. --help
        {
            const auto res = run_process(exe_path, {"--help"}, tmp.path());
            AI_CHECK_MSG(res.exit_code == 0, res.stderr_text.c_str());
            for (const char* flag : {"--task",
                                     "--data-file",
                                     "--arch",
                                     "--norm",
                                     "--pos",
                                     "--ffn",
                                     "--layers",
                                     "--heads",
                                     "--kv-heads",
                                     "--d-model",
                                     "--d-ff",
                                     "--dropout",
                                     "--epochs",
                                     "--batch-size",
                                     "--lr",
                                     "--weight-decay",
                                     "--warmup-steps",
                                     "--clip-norm",
                                     "--save-checkpoint",
                                     "--resume",
                                     "--seed",
                                     "--help"}) {
                AI_CHECK_MSG(res.stdout_text.find(flag) != std::string::npos, flag);
            }
        }

        // 2. encoder_decoder reverse save-checkpoint -> resume
        const auto ckpt = tmp.file("transformer_ed.aicp");
        {
            const auto res = run_process(exe_path,
                                         {"--task",
                                          "reverse",
                                          "--arch",
                                          "encoder_decoder",
                                          "--norm",
                                          "rmsnorm",
                                          "--pos",
                                          "rope",
                                          "--ffn",
                                          "swiglu",
                                          "--layers",
                                          "1",
                                          "--heads",
                                          "2",
                                          "--kv-heads",
                                          "1",
                                          "--d-model",
                                          "16",
                                          "--d-ff",
                                          "32",
                                          "--epochs",
                                          "2",
                                          "--batch-size",
                                          "32",
                                          "--save-checkpoint",
                                          ckpt.string(),
                                          "--seed",
                                          "42"},
                                         tmp.path());
            AI_CHECK_MSG(res.exit_code == 0, res.stderr_text.c_str());
            AI_CHECK(std::filesystem::exists(ckpt));
            AI_CHECK(res.stdout_text.find("->") != std::string::npos);
            AI_CHECK(res.stdout_text.find("params=") != std::string::npos);
            AI_CHECK(res.stdout_text.find("tok/s") != std::string::npos);
            AI_CHECK(res.stdout_text.find("lr=0.00e+00") == std::string::npos);
            AI_CHECK(res.stderr_text.find("--lr") == std::string::npos);
            AI_CHECK(res.stderr_text.find("--weight-decay") == std::string::npos);
            AI_CHECK(res.stderr_text.find("--warmup-steps") == std::string::npos);
        }
        std::string resume_epoch3_metrics;
        {
            const auto res =
                run_process(exe_path,
                            {"--task",    "reverse",     "--arch",       "encoder_decoder",
                             "--norm",    "rmsnorm",     "--pos",        "rope",
                             "--ffn",     "swiglu",      "--layers",     "1",
                             "--heads",   "2",           "--kv-heads",   "1",
                             "--d-model", "16",          "--d-ff",       "32",
                             "--epochs",  "1",           "--batch-size", "32",
                             "--resume",  ckpt.string(), "--seed",       "42"},
                            tmp.path());
            AI_CHECK_MSG(res.exit_code == 0, res.stderr_text.c_str());
            AI_CHECK(res.stdout_text.find("Epoch 3") != std::string::npos);
            AI_CHECK(res.stderr_text.find("--lr") == std::string::npos);
            AI_CHECK(res.stderr_text.find("--weight-decay") == std::string::npos);
            AI_CHECK(res.stderr_text.find("--warmup-steps") == std::string::npos);
            AI_CHECK(res.stderr_text.find("total_steps") != std::string::npos);
            resume_epoch3_metrics = extract_epoch_metrics(res.stdout_text, 3);
        }
        // Repeating the same --resume invocation produces deterministic Epoch 3 metrics.
        {
            const auto res =
                run_process(exe_path,
                            {"--task",    "reverse",     "--arch",       "encoder_decoder",
                             "--norm",    "rmsnorm",     "--pos",        "rope",
                             "--ffn",     "swiglu",      "--layers",     "1",
                             "--heads",   "2",           "--kv-heads",   "1",
                             "--d-model", "16",          "--d-ff",       "32",
                             "--epochs",  "1",           "--batch-size", "32",
                             "--resume",  ckpt.string(), "--seed",       "42"},
                            tmp.path());
            AI_CHECK_MSG(res.exit_code == 0, res.stderr_text.c_str());
            AI_CHECK(extract_epoch_metrics(res.stdout_text, 3) == resume_epoch3_metrics);
        }
        // Resume with explicit --lr, --weight-decay, and --warmup-steps warns on stderr;
        // mismatched checkpoint metadata fails pre-Epoch-1.
        {
            const auto res =
                run_process(exe_path,
                            {"--task",         "reverse", "--arch",         "encoder_decoder",
                             "--norm",         "rmsnorm", "--pos",          "rope",
                             "--ffn",          "swiglu",  "--layers",       "1",
                             "--heads",        "2",       "--kv-heads",     "1",
                             "--d-model",      "16",      "--d-ff",         "32",
                             "--epochs",       "1",       "--batch-size",   "32",
                             "--lr",           "0.001",   "--weight-decay", "0.02",
                             "--warmup-steps", "5",       "--resume",       ckpt.string(),
                             "--seed",         "42"},
                            tmp.path());
            AI_CHECK_MSG(res.exit_code == 0, res.stderr_text.c_str());
            AI_CHECK(res.stderr_text.find("--lr") != std::string::npos);
            AI_CHECK(res.stderr_text.find("--weight-decay") != std::string::npos);
            AI_CHECK(res.stderr_text.find("--warmup-steps") != std::string::npos);
        }
        {
            struct MismatchCase {
                const char* flag;
                const char* value;
                const char* expected_stderr;
            };
            const std::vector<MismatchCase> cases = {
                {"--norm", "layernorm", "parameter count"},
                {"--pos", "sinusoidal", "pos"},
                {"--ffn", "gelu", "parameter count"},
                {"--kv-heads", "2", "Shape mismatch"},
                {"--task", "sort", "task"},
            };
            for (const auto& mc : cases) {
                std::vector<std::string> args = {
                    "--task",    "reverse", "--arch",     "encoder_decoder",
                    "--norm",    "rmsnorm", "--pos",      "rope",
                    "--ffn",     "swiglu",  "--layers",   "1",
                    "--heads",   "2",       "--kv-heads", "1",
                    "--d-model", "16",      "--d-ff",     "32",
                    "--epochs",  "1",       "--resume",   ckpt.string(),
                };
                for (std::size_t i = 0; i + 1U < args.size(); i += 2U) {
                    if (args[i] == mc.flag) {
                        args[i + 1U] = mc.value;
                        break;
                    }
                }
                const auto res = run_process(exe_path, args, tmp.path());
                AI_CHECK_MSG(res.exit_code == 1, mc.flag);
                AI_CHECK_MSG(res.stderr_text.find(mc.expected_stderr) != std::string::npos,
                             res.stderr_text.c_str());
                AI_CHECK_MSG(res.stdout_text.find("Epoch ") == std::string::npos,
                             "Mismatch must fail before Epoch 1");
            }
        }
        // Same vocab_size (8) with different byte contents fails pre-Epoch-1 on vocab_bytes_hex.
        {
            const auto tsv_a = tmp.file("vocab_a.tsv");
            const auto tsv_b = tmp.file("vocab_b.tsv");
            const auto ckpt_a = tmp.file("vocab_a.aicp");
            write_text_file(tsv_a,
                            "abcd\tdcba\nbcda\tadcb\ncdab\tbadc\ndabc\tcbad\nacbd\tdbca\n"
                            "bdac\tcadb\ncadb\tbdac\ndbca\tacbd\nabdc\tcdba\ndcab\tbacd\n");
            write_text_file(tsv_b,
                            "wxyz\tzyxw\nxyzw\twzyx\nyzwx\txwzy\nzwxy\tyxwz\nwyxz\tzxwy\n"
                            "xzyw\twyxz\nywzx\txzyw\nzxwy\twyzx\nwxzy\tyzwx\nzywx\txwyz\n");
            const auto save_res = run_process(exe_path,
                                              {"--task",
                                               "file",
                                               "--data-file",
                                               tsv_a.string(),
                                               "--layers",
                                               "1",
                                               "--heads",
                                               "2",
                                               "--d-model",
                                               "16",
                                               "--d-ff",
                                               "32",
                                               "--epochs",
                                               "1",
                                               "--batch-size",
                                               "4",
                                               "--save-checkpoint",
                                               ckpt_a.string(),
                                               "--seed",
                                               "42"},
                                              tmp.path());
            AI_CHECK_MSG(save_res.exit_code == 0, save_res.stderr_text.c_str());
            const auto bad_vocab_res = run_process(exe_path,
                                                   {"--task",       "file",
                                                    "--data-file",  tsv_b.string(),
                                                    "--layers",     "1",
                                                    "--heads",      "2",
                                                    "--d-model",    "16",
                                                    "--d-ff",       "32",
                                                    "--epochs",     "1",
                                                    "--batch-size", "4",
                                                    "--resume",     ckpt_a.string(),
                                                    "--seed",       "42"},
                                                   tmp.path());
            AI_CHECK(bad_vocab_res.exit_code == 1);
            AI_CHECK_MSG(bad_vocab_res.stderr_text.find("vocab_bytes_hex") != std::string::npos,
                         bad_vocab_res.stderr_text.c_str());
            AI_CHECK_MSG(bad_vocab_res.stdout_text.find("Epoch ") == std::string::npos,
                         "vocab_bytes_hex mismatch must fail before Epoch 1");
        }

        // 3. decoder_only run
        {
            const auto res = run_process(exe_path,
                                         {"--task",
                                          "reverse",
                                          "--arch",
                                          "decoder_only",
                                          "--layers",
                                          "1",
                                          "--heads",
                                          "2",
                                          "--d-model",
                                          "16",
                                          "--d-ff",
                                          "32",
                                          "--epochs",
                                          "1",
                                          "--batch-size",
                                          "32",
                                          "--seed",
                                          "7"},
                                         tmp.path());
            AI_CHECK_MSG(res.exit_code == 0, res.stderr_text.c_str());
            AI_CHECK(res.stdout_text.find("exact=") != std::string::npos);
        }

        // 4. --task file with synthetic TSV
        {
            const auto tsv = tmp.file("pairs.tsv");
            std::ofstream out(tsv);
            out << "abc\tcba\nbcd\tdcb\ncde\tedc\ndef\tfed\nefg\tgfe\nfgh\thgf\nghi\tihg\nhij\tjih"
                   "\n";
            out.close();
            const auto res = run_process(exe_path,
                                         {"--task",
                                          "file",
                                          "--data-file",
                                          tsv.string(),
                                          "--layers",
                                          "1",
                                          "--heads",
                                          "2",
                                          "--d-model",
                                          "16",
                                          "--d-ff",
                                          "32",
                                          "--epochs",
                                          "1",
                                          "--batch-size",
                                          "4",
                                          "--seed",
                                          "42"},
                                         tmp.path());
            AI_CHECK_MSG(res.exit_code == 0, res.stderr_text.c_str());
        }

        // 5. Conflict / divisibility flags fail exit 1
        {
            const auto res = run_process(exe_path, {"--d-model", "18", "--heads", "4"}, tmp.path());
            AI_CHECK(res.exit_code == 1);
        }
        {
            const auto res = run_process(exe_path, {"--task", "file"}, tmp.path());
            AI_CHECK(res.exit_code == 1);
        }

        std::cout << "test_transformer_e2e: PASS\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "test_transformer_e2e exception: " << ex.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "test_transformer_e2e unknown exception\n";
        return 1;
    }
}
