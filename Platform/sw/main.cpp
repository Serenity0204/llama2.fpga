#include <stdio.h>

#include "common/PlatformConfig.hpp"
#include "console/LLMConsole.hpp"
#include "console/Menu.hpp"

namespace
{

    void printSystemInfo()
    {
        printf("[INFO] TinyRISC-V SoC Platform\n");
        printf("[INFO] DDR3 Range: 0x%08x - 0x%08x\n", static_cast<unsigned>(DDR_BASE),
               static_cast<unsigned>(DDR_BASE + DDR_SIZE - 1u));
        printf("[INFO] Custom accelerator interface: CUSTOM-0\n");
        printf("[INFO] Clock: %u Hz\n", static_cast<unsigned>(PLATFORM_CLOCK_HZ));
        printf("[INFO] Llama2 model region: 0x%08x - 0x%08x\n", static_cast<unsigned>(MODEL_REGION_BASE),
               static_cast<unsigned>(MODEL_REGION_END - 1u));
    }

    const MenuItem MAIN_ITEMS[] = {
        {'t', "Llama2 fixed-prompt inference", &LLMConsole::runFixed},
        {'i', "Llama2 interactive inference", &LLMConsole::runInteractive},
        {'s', "System info", &printSystemInfo},
        {'\0', nullptr, nullptr},
    };

    const Menu MAIN_MENU = {
        "TinyRISC-V SoC Platform",
        "main",
        MAIN_ITEMS,
    };

} // namespace

int main()
{
    menuRun(MAIN_MENU);
    return 0;
}
