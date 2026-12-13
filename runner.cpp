#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
using namespace std;
static int sweepSlots = 0;
#ifdef CPU
#include "reference.inc"
#else
#include BACKEND
#endif
int main(int argc, char **argv) {
#ifdef _WIN32
  _setmode(0, _O_BINARY);
  _setmode(1, _O_BINARY);
#endif
#if defined(UCC_VK_PROFILE) || defined(UCC_CL_BATCH)
  if (argc >= 6 && (string(argv[argc-1]) == "slots8" ||
                    string(argv[argc-1]) == "slots16")) {
    sweepSlots = string(argv[--argc]) == "slots8" ? 8 : 16;
  }
#endif
#ifdef UCC_VK_PROFILE
  if (argc == 6) {
    vkMode = argv[5];
    if (vkMode != "first" && vkMode != "local" && vkMode != "batch16" &&
        vkMode != "host144" && vkMode != "shuffle144")
      return 2;
  } else
#endif
  if (argc != 5)
    return 2;
#ifdef UCC_VK_PROFILE
  if (sweepSlots && vkMode != "host144" && vkMode != "shuffle144") return 2;
#endif
  int n = atoi(argv[2]), width = atoi(argv[3]), inputs = atoi(argv[4]);
  if (n < 1 || n > 16777216 || width < 1 || width > 1024 || inputs < 1 ||
      inputs > 2)
    return 2;
  vector<float> data(n * (inputs + 1) + width);
  size_t bytes = data.size() * sizeof(float);
  if (!cin.read((char *)data.data(), bytes))
    return 3;
#ifdef CPU
  run(data.data(), n);
#else
  ifstream f(argv[1], ios::binary);
  string code((istreambuf_iterator<char>(f)), {});
  if (code.empty())
    return 4;
  execute(data.data(), bytes, n, width, code);
#endif
  cout.write((char *)data.data(), bytes);
}
