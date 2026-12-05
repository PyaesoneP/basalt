// include/basalt/models/qwen4moe/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace basalt::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace basalt::program

namespace basalt::models::qwen4moe {
using namespace basalt::program;
namespace cli { using namespace basalt::program::cli; }
namespace serve { using namespace basalt::program::serve; }
namespace tokenizer { using namespace basalt::program::tokenizer; }
}  // namespace basalt::models::qwen4moe
