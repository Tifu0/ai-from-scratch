#include "test_io_helpers.hpp"
#include "test_utils.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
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

std::string read_binary_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return {};
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

void write_text_file(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    AI_CHECK_MSG(out.is_open(), "failed to open temp corpus file for writing");
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.flush();
    AI_CHECK_MSG(out.good(), "failed to flush temp corpus file");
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
    auto utf8_to_wide = [](std::string_view utf8) -> std::wstring {
        if (utf8.empty()) {
            return {};
        }
        const int needed = ::MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
        AI_CHECK_MSG(needed > 0, "MultiByteToWideChar failed while converting UTF-8 argument");
        std::wstring wide(static_cast<std::size_t>(needed), L'\0');
        const int written = ::MultiByteToWideChar(CP_UTF8,
                                                  MB_ERR_INVALID_CHARS,
                                                  utf8.data(),
                                                  static_cast<int>(utf8.size()),
                                                  wide.data(),
                                                  needed);
        AI_CHECK_MSG(written == needed, "MultiByteToWideChar returned unexpected length");
        return wide;
    };

    auto quote_win_arg = [](const std::wstring& arg) {
        std::wstring quoted = L"\"";
        std::size_t backslashes = 0U;
        for (const wchar_t ch : arg) {
            if (ch == L'\\') {
                ++backslashes;
            } else if (ch == L'"') {
                quoted.append(backslashes * 2U + 1U, L'\\');
                quoted.push_back(L'"');
                backslashes = 0U;
            } else {
                quoted.append(backslashes, L'\\');
                backslashes = 0U;
                quoted.push_back(ch);
            }
        }
        quoted.append(backslashes * 2U, L'\\');
        quoted.push_back(L'"');
        return quoted;
    };

    const std::wstring exe_w = exe_path.wstring();
    std::wstring cmdline = quote_win_arg(exe_w);
    for (const std::string& arg : args) {
        cmdline += L' ';
        cmdline += quote_win_arg(utf8_to_wide(arg));
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_out = ::CreateFileW(out_file.wstring().c_str(),
                                 GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &sa,
                                 CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL,
                                 nullptr);
    HANDLE h_err = ::CreateFileW(err_file.wstring().c_str(),
                                 GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &sa,
                                 CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL,
                                 nullptr);
    AI_CHECK_MSG(h_out != INVALID_HANDLE_VALUE && h_err != INVALID_HANDLE_VALUE,
                 "Failed to create stdout/stderr capture files");

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = h_out;
    si.hStdError = h_err;
    si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back(L'\0');
    const BOOL ok = ::CreateProcessW(
        exe_w.c_str(), mutable_cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    ::CloseHandle(h_out);
    ::CloseHandle(h_err);
    AI_CHECK_MSG(ok == TRUE, "CreateProcessW failed for ai_llm executable");

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hProcess);
    ::CloseHandle(pi.hThread);

    return ProcessResult{
        static_cast<int>(exit_code), read_binary_file(out_file), read_binary_file(err_file)};
#else
    const pid_t pid = ::fork();
    AI_CHECK_MSG(pid >= 0, "fork failed for ai_llm executable");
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
        for (std::string& a : argv_storage) {
            argv_ptrs.push_back(a.data());
        }
        argv_ptrs.push_back(nullptr);
        ::execv(exe_path.c_str(), argv_ptrs.data());
        _exit(127);
    }

    int status = 0;
    ::waitpid(pid, &status, 0);
    const int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return ProcessResult{exit_code, read_binary_file(out_file), read_binary_file(err_file)};
#endif
}

struct LoggedStep {
    std::size_t step{0};
    double loss{0.0};
    double ppl{0.0};
    double lr{0.0};
};

std::optional<double> parse_kv_double(std::string_view line, std::string_view key) {
    const std::size_t pos = line.find(key);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    const std::size_t val_start = pos + key.size();
    std::size_t val_end = line.find_first_of(" |/\r\n", val_start);
    if (val_end == std::string_view::npos) {
        val_end = line.size();
    }
    const std::string token(line.substr(val_start, val_end - val_start));
    if (token == "n/a") {
        return std::nullopt;
    }
    try {
        std::size_t idx = 0;
        const double value = std::stod(token, &idx);
        if (idx != token.size()) {
            return std::nullopt;
        }
        return value;
    } catch (...) {
        return std::nullopt;
    }
}

std::vector<LoggedStep> parse_logged_steps(const std::string& stdout_text) {
    std::vector<LoggedStep> steps;
    std::istringstream iss(stdout_text);
    std::string line;
    while (std::getline(iss, line)) {
        const std::size_t spos = line.find("step=");
        if (spos == std::string::npos) {
            continue;
        }
        const std::size_t slash = line.find('/', spos + 5U);
        if (slash == std::string::npos) {
            continue;
        }
        std::size_t step_num = 0;
        const auto [ptr, ec] =
            std::from_chars(line.data() + spos + 5U, line.data() + slash, step_num);
        if (ec != std::errc{} || ptr != line.data() + slash) {
            continue;
        }
        const auto loss = parse_kv_double(line, "loss=");
        const auto ppl = parse_kv_double(line, "ppl=");
        const auto lr = parse_kv_double(line, "lr=");
        if (loss.has_value() && ppl.has_value() && lr.has_value()) {
            steps.push_back(LoggedStep{step_num, *loss, *ppl, *lr});
        }
    }
    return steps;
}

int run_tests(int argc, char* argv[]) {
    AI_CHECK_MSG(argc == 2 && argv[1] != nullptr, "Expected path to ai_llm executable");
    const std::filesystem::path exe(argv[1]);
    ai::test::TempDirGuard temp("llm_e2e");

    const std::filesystem::path corpus = temp.file("corpus.txt");
    const std::filesystem::path bpe_path = temp.file("bpe.bin");
    const std::filesystem::path tokens_path = temp.file("data.bin");
    const std::filesystem::path save_dir = temp.file("ckpts");

    const std::vector<std::string_view> subjects = {
        "a bright fox", "an old owl", "a tiny cat", "a calm deer", "a brave wolf", "a kind bear"};
    const std::vector<std::string_view> actions = {"read a book",
                                                   "found a map",
                                                   "crossed the brook",
                                                   "built a fire",
                                                   "sang a song",
                                                   "kept a lamp"};
    const std::vector<std::string_view> places = {"in the village",
                                                  "by the river",
                                                  "near the pine",
                                                  "on the hill",
                                                  "under the moon",
                                                  "at the gate"};
    std::string text;
    for (int i = 0; i < 6; ++i) {
        for (std::size_t s = 0; s < subjects.size(); ++s) {
            for (std::size_t a = 0; a < actions.size(); ++a) {
                const std::size_t p = (s + a + static_cast<std::size_t>(i)) % places.size();
                text += "Once upon a time ";
                text += places[p];
                text += ", ";
                text += subjects[s];
                text += " ";
                text += actions[a];
                text += ". ";
            }
        }
    }
    write_text_file(corpus, text);

    // 1. Help & invalid invocations
    {
        const auto help = run_process(exe, {"--help"}, temp.path());
        AI_CHECK_MSG(help.exit_code == 0 &&
                         help.stdout_text.find("tokenize") != std::string::npos &&
                         help.stdout_text.find("train") != std::string::npos &&
                         help.stdout_text.find("generate") != std::string::npos,
                     "--help must exit 0 and list all subcommands");
        const auto bad = run_process(exe, {}, temp.path());
        AI_CHECK_MSG(bad.exit_code == 1, "missing subcommand must exit 1");
    }

    // 2. tokenize -> produces valid AIBP and AITD files
    {
        const auto res = run_process(exe,
                                     {"tokenize",
                                      "--input",
                                      corpus.string(),
                                      "--vocab-size",
                                      "320",
                                      "--out-tokenizer",
                                      bpe_path.string(),
                                      "--out-tokens",
                                      tokens_path.string()},
                                     temp.path());
        AI_CHECK_MSG(res.exit_code == 0, "tokenize subcommand failed");
        const std::string bpe_bytes = read_binary_file(bpe_path);
        const std::string tok_bytes = read_binary_file(tokens_path);
        AI_CHECK_MSG(bpe_bytes.size() > 8U && bpe_bytes.substr(0, 4) == "AIBP",
                     "bpe.bin must have AIBP magic");
        AI_CHECK_MSG(tok_bytes.size() > 24U && tok_bytes.substr(0, 4) == "AITD",
                     "data.bin must have AITD magic");
    }

    // 3. train part 1 (--steps 30 --stop-at-step 15) reduces loss and perplexity and saves ckpts
    const auto train1 = run_process(exe,
                                    {"train",
                                     "--tokens",
                                     tokens_path.string(),
                                     "--tokenizer",
                                     bpe_path.string(),
                                     "--layers",
                                     "2",
                                     "--heads",
                                     "2",
                                     "--kv-heads",
                                     "1",
                                     "--d-model",
                                     "32",
                                     "--d-ff",
                                     "64",
                                     "--seq-len",
                                     "16",
                                     "--batch-size",
                                     "8",
                                     "--grad-accum",
                                     "1",
                                     "--steps",
                                     "30",
                                     "--stop-at-step",
                                     "15",
                                     "--lr",
                                     "8e-3",
                                     "--warmup-steps",
                                     "5",
                                     "--clip-norm",
                                     "1.0",
                                     "--log-every",
                                     "1",
                                     "--eval-every",
                                     "5",
                                     "--save-every",
                                     "5",
                                     "--save-dir",
                                     save_dir.string(),
                                     "--seed",
                                     "42"},
                                    temp.path());
    AI_CHECK_MSG(train1.exit_code == 0, "train part 1 failed");
    AI_CHECK_MSG(std::filesystem::exists(save_dir / "best.ckpt") &&
                     std::filesystem::exists(save_dir / "latest.ckpt"),
                 "train must save best.ckpt and latest.ckpt");
    const auto steps1 = parse_logged_steps(train1.stdout_text);
    AI_CHECK_MSG(steps1.size() >= 2U && steps1.front().step == 1U && steps1.back().step == 15U,
                 "train part 1 must log steps 1..15");
    AI_CHECK_MSG(steps1.back().loss < steps1.front().loss && steps1.back().ppl < steps1.front().ppl,
                 "train part 1 must reduce loss and perplexity");

    // 4. Mismatched --steps on --resume must exit 1
    {
        const auto bad_steps = run_process(exe,
                                           {"train",
                                            "--tokens",
                                            tokens_path.string(),
                                            "--tokenizer",
                                            bpe_path.string(),
                                            "--layers",
                                            "2",
                                            "--heads",
                                            "2",
                                            "--kv-heads",
                                            "1",
                                            "--d-model",
                                            "32",
                                            "--d-ff",
                                            "64",
                                            "--seq-len",
                                            "16",
                                            "--batch-size",
                                            "8",
                                            "--steps",
                                            "40",
                                            "--save-dir",
                                            save_dir.string(),
                                            "--resume",
                                            (save_dir / "latest.ckpt").string()},
                                           temp.path());
        AI_CHECK_MSG(bad_steps.exit_code == 1, "mismatched --steps on --resume must exit 1");
    }

    // 5. train --resume with matching --steps 30 continues steps 16..30 smoothly
    const auto train2 = run_process(exe,
                                    {"train",
                                     "--tokens",
                                     tokens_path.string(),
                                     "--tokenizer",
                                     bpe_path.string(),
                                     "--layers",
                                     "2",
                                     "--heads",
                                     "2",
                                     "--kv-heads",
                                     "1",
                                     "--d-model",
                                     "32",
                                     "--d-ff",
                                     "64",
                                     "--seq-len",
                                     "16",
                                     "--batch-size",
                                     "8",
                                     "--grad-accum",
                                     "1",
                                     "--steps",
                                     "30",
                                     "--lr",
                                     "8e-3",
                                     "--warmup-steps",
                                     "5",
                                     "--clip-norm",
                                     "1.0",
                                     "--log-every",
                                     "1",
                                     "--eval-every",
                                     "5",
                                     "--save-every",
                                     "5",
                                     "--save-dir",
                                     save_dir.string(),
                                     "--resume",
                                     (save_dir / "latest.ckpt").string(),
                                     "--seed",
                                     "42"},
                                    temp.path());
    AI_CHECK_MSG(train2.exit_code == 0, "train --resume failed");
    const auto steps2 = parse_logged_steps(train2.stdout_text);
    AI_CHECK_MSG(!steps2.empty() && steps2.front().step == 16U && steps2.back().step == 30U,
                 "train --resume must log steps 16..30");
    // LR continues monotonically downward on cosine curve without resetting to warmup
    AI_CHECK_MSG(steps2.front().lr <= steps1.back().lr && steps2.front().lr > steps2.back().lr,
                 "resumed LR must continue descending smoothly on cosine curve");
    // No loss spike back to untrained initial step-1 loss
    AI_CHECK_MSG(steps2.front().loss < steps1.front().loss * 0.85,
                 "resumed loss must not spike back to initial untrained loss");

    // 6. Re-resuming completed checkpoint exits 0 cleanly
    {
        const auto noop = run_process(exe,
                                      {"train",
                                       "--tokens",
                                       tokens_path.string(),
                                       "--tokenizer",
                                       bpe_path.string(),
                                       "--layers",
                                       "2",
                                       "--heads",
                                       "2",
                                       "--kv-heads",
                                       "1",
                                       "--d-model",
                                       "32",
                                       "--d-ff",
                                       "64",
                                       "--seq-len",
                                       "16",
                                       "--steps",
                                       "30",
                                       "--save-dir",
                                       save_dir.string(),
                                       "--resume",
                                       (save_dir / "latest.ckpt").string()},
                                      temp.path());
        AI_CHECK_MSG(noop.exit_code == 0, "resuming completed checkpoint must exit 0 cleanly");
        AI_CHECK_MSG(noop.stderr_text.find("Warning:") != std::string::npos,
                     "resuming with mismatched default batch_size must warn on stderr");
    }

    // 6b. --resume rejects changed --val-split and changed dataset, warns on changed --seed
    {
        const auto bad_split = run_process(exe,
                                           {"train",
                                            "--tokens",
                                            tokens_path.string(),
                                            "--tokenizer",
                                            bpe_path.string(),
                                            "--layers",
                                            "2",
                                            "--heads",
                                            "2",
                                            "--kv-heads",
                                            "1",
                                            "--d-model",
                                            "32",
                                            "--d-ff",
                                            "64",
                                            "--seq-len",
                                            "16",
                                            "--batch-size",
                                            "8",
                                            "--steps",
                                            "30",
                                            "--val-split",
                                            "0.2",
                                            "--save-dir",
                                            save_dir.string(),
                                            "--resume",
                                            (save_dir / "latest.ckpt").string()},
                                           temp.path());
        AI_CHECK_MSG(bad_split.exit_code == 1, "--resume with changed --val-split must exit 1");

        const std::filesystem::path alt_tokens = temp.file("alt_data.bin");
        const std::filesystem::path alt_bpe = temp.file("alt_bpe.bin");
        const std::filesystem::path alt_corpus = temp.file("alt_corpus.txt");
        write_text_file(alt_corpus, text + "extra trailing tokens for dataset hash change. ");
        AI_CHECK_MSG(run_process(exe,
                                 {"tokenize",
                                  "--input",
                                  alt_corpus.string(),
                                  "--vocab-size",
                                  "320",
                                  "--out-tokenizer",
                                  alt_bpe.string(),
                                  "--out-tokens",
                                  alt_tokens.string()},
                                 temp.path())
                             .exit_code == 0,
                     "tokenize modified corpus failed");
        const auto bad_data = run_process(exe,
                                          {"train",
                                           "--tokens",
                                           alt_tokens.string(),
                                           "--tokenizer",
                                           bpe_path.string(),
                                           "--layers",
                                           "2",
                                           "--heads",
                                           "2",
                                           "--kv-heads",
                                           "1",
                                           "--d-model",
                                           "32",
                                           "--d-ff",
                                           "64",
                                           "--seq-len",
                                           "16",
                                           "--batch-size",
                                           "8",
                                           "--steps",
                                           "30",
                                           "--save-dir",
                                           save_dir.string(),
                                           "--resume",
                                           (save_dir / "latest.ckpt").string()},
                                          temp.path());
        AI_CHECK_MSG(bad_data.exit_code == 1, "--resume with changed dataset must exit 1");

        const auto warn_seed = run_process(exe,
                                           {"train",
                                            "--tokens",
                                            tokens_path.string(),
                                            "--tokenizer",
                                            bpe_path.string(),
                                            "--layers",
                                            "2",
                                            "--heads",
                                            "2",
                                            "--kv-heads",
                                            "1",
                                            "--d-model",
                                            "32",
                                            "--d-ff",
                                            "64",
                                            "--seq-len",
                                            "16",
                                            "--batch-size",
                                            "8",
                                            "--steps",
                                            "30",
                                            "--seed",
                                            "99",
                                            "--save-dir",
                                            save_dir.string(),
                                            "--resume",
                                            (save_dir / "latest.ckpt").string()},
                                           temp.path());
        AI_CHECK_MSG(warn_seed.exit_code == 0 &&
                         warn_seed.stderr_text.find("Warning:") != std::string::npos &&
                         warn_seed.stderr_text.find("seed") != std::string::npos,
                     "--resume with changed --seed must warn explicitly on stderr");

        const auto warn_overrides = run_process(exe,
                                                {"train",
                                                 "--tokens",
                                                 tokens_path.string(),
                                                 "--tokenizer",
                                                 bpe_path.string(),
                                                 "--layers",
                                                 "2",
                                                 "--heads",
                                                 "2",
                                                 "--kv-heads",
                                                 "1",
                                                 "--d-model",
                                                 "32",
                                                 "--d-ff",
                                                 "64",
                                                 "--seq-len",
                                                 "16",
                                                 "--batch-size",
                                                 "4",
                                                 "--grad-accum",
                                                 "2",
                                                 "--lr",
                                                 "1e-3",
                                                 "--min-lr",
                                                 "1e-4",
                                                 "--weight-decay",
                                                 "0.05",
                                                 "--warmup-steps",
                                                 "2",
                                                 "--steps",
                                                 "30",
                                                 "--save-dir",
                                                 save_dir.string(),
                                                 "--resume",
                                                 (save_dir / "latest.ckpt").string()},
                                                temp.path());
        AI_CHECK_MSG(warn_overrides.exit_code == 0 &&
                         warn_overrides.stderr_text.find("--batch-size") != std::string::npos &&
                         warn_overrides.stderr_text.find("--grad-accum") != std::string::npos &&
                         warn_overrides.stderr_text.find("--lr") != std::string::npos &&
                         warn_overrides.stderr_text.find("--min-lr") != std::string::npos &&
                         warn_overrides.stderr_text.find("--weight-decay") != std::string::npos &&
                         warn_overrides.stderr_text.find("--warmup-steps") != std::string::npos,
                     "--resume with changed training hyperparameters must warn for each flag");

        const auto bad_min_lr = run_process(exe,
                                            {"train",
                                             "--tokens",
                                             tokens_path.string(),
                                             "--tokenizer",
                                             bpe_path.string(),
                                             "--layers",
                                             "2",
                                             "--heads",
                                             "2",
                                             "--kv-heads",
                                             "1",
                                             "--d-model",
                                             "32",
                                             "--d-ff",
                                             "64",
                                             "--seq-len",
                                             "16",
                                             "--batch-size",
                                             "8",
                                             "--lr",
                                             "1e-3",
                                             "--min-lr",
                                             "2e-3",
                                             "--steps",
                                             "5"},
                                            temp.path());
        AI_CHECK_MSG(bad_min_lr.exit_code == 1, "--min-lr > --lr must exit 1");
    }

    // 6c. Exact 10+10 --resume vs 20 uninterrupted CLI parity
    {
        const std::filesystem::path full20_dir = temp.file("ckpts_full20");
        const std::filesystem::path split10_dir = temp.file("ckpts_split10");
        const auto run20 = run_process(exe,
                                       {"train",
                                        "--tokens",
                                        tokens_path.string(),
                                        "--tokenizer",
                                        bpe_path.string(),
                                        "--layers",
                                        "2",
                                        "--heads",
                                        "2",
                                        "--kv-heads",
                                        "1",
                                        "--d-model",
                                        "32",
                                        "--d-ff",
                                        "64",
                                        "--seq-len",
                                        "16",
                                        "--batch-size",
                                        "8",
                                        "--grad-accum",
                                        "1",
                                        "--steps",
                                        "20",
                                        "--lr",
                                        "8e-3",
                                        "--warmup-steps",
                                        "4",
                                        "--clip-norm",
                                        "1.0",
                                        "--log-every",
                                        "1",
                                        "--eval-every",
                                        "10",
                                        "--save-every",
                                        "10",
                                        "--save-dir",
                                        full20_dir.string(),
                                        "--seed",
                                        "42"},
                                       temp.path());
        const auto run10a = run_process(exe,
                                        {"train",
                                         "--tokens",
                                         tokens_path.string(),
                                         "--tokenizer",
                                         bpe_path.string(),
                                         "--layers",
                                         "2",
                                         "--heads",
                                         "2",
                                         "--kv-heads",
                                         "1",
                                         "--d-model",
                                         "32",
                                         "--d-ff",
                                         "64",
                                         "--seq-len",
                                         "16",
                                         "--batch-size",
                                         "8",
                                         "--grad-accum",
                                         "1",
                                         "--steps",
                                         "20",
                                         "--stop-at-step",
                                         "10",
                                         "--lr",
                                         "8e-3",
                                         "--warmup-steps",
                                         "4",
                                         "--clip-norm",
                                         "1.0",
                                         "--log-every",
                                         "1",
                                         "--eval-every",
                                         "10",
                                         "--save-every",
                                         "10",
                                         "--save-dir",
                                         split10_dir.string(),
                                         "--seed",
                                         "42"},
                                        temp.path());
        const auto run10b = run_process(exe,
                                        {"train",
                                         "--tokens",
                                         tokens_path.string(),
                                         "--tokenizer",
                                         bpe_path.string(),
                                         "--layers",
                                         "2",
                                         "--heads",
                                         "2",
                                         "--kv-heads",
                                         "1",
                                         "--d-model",
                                         "32",
                                         "--d-ff",
                                         "64",
                                         "--seq-len",
                                         "16",
                                         "--batch-size",
                                         "8",
                                         "--grad-accum",
                                         "1",
                                         "--steps",
                                         "20",
                                         "--clip-norm",
                                         "1.0",
                                         "--log-every",
                                         "1",
                                         "--eval-every",
                                         "10",
                                         "--save-every",
                                         "10",
                                         "--save-dir",
                                         split10_dir.string(),
                                         "--resume",
                                         (split10_dir / "latest.ckpt").string(),
                                         "--seed",
                                         "42"},
                                        temp.path());
        AI_CHECK_MSG(run20.exit_code == 0 && run10a.exit_code == 0 && run10b.exit_code == 0,
                     "10+10 resume parity runs failed");
        AI_CHECK_MSG(run10b.stderr_text.find("Warning:") == std::string::npos,
                     "clean matching --resume must not emit warnings");
        const auto full_steps = parse_logged_steps(run20.stdout_text);
        const auto res_steps = parse_logged_steps(run10b.stdout_text);
        AI_CHECK_MSG(full_steps.size() == 20U && res_steps.size() == 10U &&
                         full_steps.back().loss == res_steps.back().loss &&
                         full_steps.back().ppl == res_steps.back().ppl &&
                         full_steps.back().lr == res_steps.back().lr,
                     "10+10 --resume must match 20 uninterrupted steps identically");
    }

    // 7. generate without architecture flags: deterministic for same seed, divergent across seeds
    const auto gen_a = run_process(exe,
                                   {"generate",
                                    "--checkpoint",
                                    (save_dir / "best.ckpt").string(),
                                    "--tokenizer",
                                    bpe_path.string(),
                                    "--prompt",
                                    "Once upon",
                                    "--max-new-tokens",
                                    "24",
                                    "--temperature",
                                    "0.9",
                                    "--top-k",
                                    "20",
                                    "--top-p",
                                    "0.95",
                                    "--rep-penalty",
                                    "1.1",
                                    "--seed",
                                    "42"},
                                   temp.path());
    const auto gen_b = run_process(exe,
                                   {"generate",
                                    "--checkpoint",
                                    (save_dir / "best.ckpt").string(),
                                    "--tokenizer",
                                    bpe_path.string(),
                                    "--prompt",
                                    "Once upon",
                                    "--max-new-tokens",
                                    "24",
                                    "--temperature",
                                    "0.9",
                                    "--top-k",
                                    "20",
                                    "--top-p",
                                    "0.95",
                                    "--rep-penalty",
                                    "1.1",
                                    "--seed",
                                    "42"},
                                   temp.path());
    AI_CHECK_MSG(gen_a.exit_code == 0 && gen_b.exit_code == 0, "generate failed");
    AI_CHECK_MSG(
        gen_a.stdout_text == gen_b.stdout_text && gen_a.stdout_text.find("Once upon") == 0U,
        "generate with identical seed must be deterministic and start with prompt");

    bool saw_diff = false;
    for (const char* seed : {"7", "99", "1234", "2026"}) {
        const auto gen_c = run_process(exe,
                                       {"generate",
                                        "--checkpoint",
                                        (save_dir / "best.ckpt").string(),
                                        "--tokenizer",
                                        bpe_path.string(),
                                        "--prompt",
                                        "Once upon",
                                        "--max-new-tokens",
                                        "24",
                                        "--temperature",
                                        "0.9",
                                        "--top-k",
                                        "20",
                                        "--top-p",
                                        "0.95",
                                        "--rep-penalty",
                                        "1.1",
                                        "--seed",
                                        seed},
                                       temp.path());
        AI_CHECK_MSG(gen_c.exit_code == 0, "generate with alternate seed failed");
        if (gen_c.stdout_text != gen_a.stdout_text) {
            saw_diff = true;
            break;
        }
    }
    AI_CHECK_MSG(saw_diff, "generate should differ across seeds when temperature > 0");

    // 8. Mismatched tokenizer fails cleanly
    {
        const std::filesystem::path bad_tok = temp.file("other_bpe.bin");
        const std::filesystem::path bad_data = temp.file("other_data.bin");
        const std::filesystem::path bad_corpus = temp.file("other_corpus.txt");
        write_text_file(bad_corpus, "zzzz yyyy xxxx wwww zzzz yyyy xxxx wwww ");
        AI_CHECK_MSG(run_process(exe,
                                 {"tokenize",
                                  "--input",
                                  bad_corpus.string(),
                                  "--vocab-size",
                                  "320",
                                  "--out-tokenizer",
                                  bad_tok.string(),
                                  "--out-tokens",
                                  bad_data.string()},
                                 temp.path())
                             .exit_code == 0,
                     "tokenize alternate corpus failed");
        const auto mismatch = run_process(exe,
                                          {"generate",
                                           "--checkpoint",
                                           (save_dir / "best.ckpt").string(),
                                           "--tokenizer",
                                           bad_tok.string(),
                                           "--prompt",
                                           "Once upon",
                                           "--max-new-tokens",
                                           "8"},
                                          temp.path());
        AI_CHECK_MSG(mismatch.exit_code == 1, "mismatched tokenizer must exit 1");
    }

    // 9. generate edge cases: oversized prompt leaves stdout clean; max-new-tokens=0 and prompt=""
    {
        const std::string long_prompt(64U, 'A');
        const auto too_long = run_process(exe,
                                          {"generate",
                                           "--checkpoint",
                                           (save_dir / "best.ckpt").string(),
                                           "--tokenizer",
                                           bpe_path.string(),
                                           "--prompt",
                                           long_prompt,
                                           "--max-new-tokens",
                                           "4"},
                                          temp.path());
        AI_CHECK_MSG(too_long.exit_code == 1 && too_long.stdout_text.empty(),
                     "oversized prompt must exit 1 without printing to stdout");

        const auto zero_tok = run_process(exe,
                                          {"generate",
                                           "--checkpoint",
                                           (save_dir / "best.ckpt").string(),
                                           "--tokenizer",
                                           bpe_path.string(),
                                           "--prompt",
                                           "Once upon",
                                           "--max-new-tokens",
                                           "0"},
                                          temp.path());
        AI_CHECK_MSG(zero_tok.exit_code == 0 && (zero_tok.stdout_text == "Once upon\n" ||
                                                 zero_tok.stdout_text == "Once upon\r\n"),
                     "generate with --max-new-tokens 0 must print prompt + newline");

        const auto empty_prompt = run_process(exe,
                                              {"generate",
                                               "--checkpoint",
                                               (save_dir / "best.ckpt").string(),
                                               "--tokenizer",
                                               bpe_path.string(),
                                               "--prompt",
                                               "",
                                               "--max-new-tokens",
                                               "0"},
                                              temp.path());
        AI_CHECK_MSG(empty_prompt.exit_code == 0 &&
                         (empty_prompt.stdout_text == "\n" || empty_prompt.stdout_text == "\r\n"),
                     "generate with empty prompt and --max-new-tokens 0 must exit 0 cleanly");

        const std::string utf8_prompt = "caf\xC3\xA9 \xF0\x9F\x9A\x80";
        const auto utf8_echo = run_process(exe,
                                           {"generate",
                                            "--checkpoint",
                                            (save_dir / "best.ckpt").string(),
                                            "--tokenizer",
                                            bpe_path.string(),
                                            "--prompt",
                                            utf8_prompt,
                                            "--max-new-tokens",
                                            "0"},
                                           temp.path());
        AI_CHECK_MSG(utf8_echo.exit_code == 0 && (utf8_echo.stdout_text == utf8_prompt + "\n" ||
                                                  utf8_echo.stdout_text == utf8_prompt + "\r\n"),
                     "generate must preserve non-ASCII UTF-8 --prompt bytes losslessly");
    }

    std::cout << "MiniLLM E2E tests passed.\n";
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        return run_tests(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << "Unhandled exception in test_llm_e2e: " << err.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "Unknown unhandled exception in test_llm_e2e\n";
        return 1;
    }
}
