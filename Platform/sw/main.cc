#include <stdio.h>

#include "llama2/console.h"
#include "menu.h"
#include "perf.h"
#include "platform_config.h"
#include "proj_menu.h"

namespace {

void do_system_info(void) {
  printf("[INFO] TinyRISC-V SoC Platform\n");
  printf("[INFO] DDR3 Range: 0x60000000 - 0x6FFFFFFF\n");
  printf("[INFO] Custom accelerator interface: CUSTOM-0\n");
  printf("[INFO] Clock: %u Hz\n", (unsigned)PLATFORM_CLOCK_HZ);
  printf("[INFO] Active model: TinyStories 260K (Llama2 Q8_0)\n");
  perf_print_now();
}

const MenuItem kMainItems[] = {
    MENU_ITEM('l', "Lab menu", lab_menu_run),
    MENU_ITEM('t', "Llama2 fixed-prompt inference", llama2_run_fixed),
    MENU_ITEM('i', "Llama2 interactive inference", llama2_run_interactive),
    MENU_ITEM('p', "Performance counter tests", perf_test_menu),
    MENU_ITEM('s', "System info", do_system_info),
    MENU_SENTINEL,
};

const Menu kMainMenu = {
    "TinyRISC-V SoC Platform",
    "main",
    kMainItems,
};

}  // namespace

int main(void) {
  menu_run(&kMainMenu);
  return 0;
}
