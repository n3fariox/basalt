// include/basalt/kernels/scratch_warm.hpp - grow a stream's scratch (private memory) before its graphs need it.
//
// HIP on Windows keeps one scratch buffer a stream and grows it when a kernel needs more private memory than it
// holds; the growth waits for the stream to go idle first.  A decode window's graph has kernels that wait on words the
// host raises only once the launch returns, so a growth inside it never ends.  Kernels across the range of private
// sizes, run once on the stream while nothing waits there, leave its buffer at its largest.  On CUDA a no-op.
#pragma once

namespace basalt::kernels {

/// Run the warm kernels on `stream` and wait for them.  Returns false (after logging) on an error.
bool scratch_warm(void* stream);

}  // namespace basalt::kernels
