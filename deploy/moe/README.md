# Optional GB10 MoE routing experiment

Use a trusted Linux Basalt checkout at revision
03718b9a0848be2d71a2899b89dfb80c096b8758 with a completed CUDA 13 Release
build in build/ using CMake Unix Makefiles. Run from the Basalt root.

~~~bash
python3 /path/to/SkyDrift/deploy/moe/build.py
~~~

The script compiles temporary copies of the layout and routing units with
the original compiler flags and relinks bin/basalt-skydrift. It leaves the
stock bin/basalt and sources intact. Use the new binary with the same serve
arguments for a single GB10 with Qwen4 NVFP4. Switch back to the stock
binary to restore the original policy.

The FP4 threshold drops from 1024 to 256 tokens and the default streaming
threshold from 2048 to 256. Both affect scratch sizing and dispatch.
The peer threshold stays unchanged. Compare full task outcomes as well as
latency before deploying. Numerical equivalence is not guaranteed.
