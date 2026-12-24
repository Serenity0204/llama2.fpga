#include "console/Menu.hpp"

#include <stdio.h>
#include <string.h>

#include "hal/UART.hpp"

namespace
{

    void clearScreen()
    {
        printf("\033[2J\033[H");
    }

    void printMenu(const Menu& menu)
    {
        char underline[80];
        size_t titleLen = strlen(menu.title);
        if (titleLen >= sizeof(underline))
        {
            titleLen = sizeof(underline) - 1u;
        }

        memset(underline, '=', titleLen);
        underline[titleLen] = '\0';

        printf("\n%s\n%s\n", menu.title, underline);
        for (size_t i = 0; menu.items[i].selection != '\0'; ++i)
        {
            printf(" %c: %s\n", menu.items[i].selection, menu.items[i].description);
        }
        printf("%s> ", menu.prompt);
        fflush(stdout);
    }

    const MenuItem* readSelection(const Menu& menu)
    {
        char c = '\0';
        do
        {
            c = UART::getChar();
        } while (c == '\n' || c == '\r');

        UART::putChar(c);
        clearScreen();

        for (size_t i = 0; menu.items[i].selection != '\0'; ++i)
        {
            if (c == menu.items[i].selection)
            {
                return &menu.items[i];
            }
        }

        printf(" *unknown*\n");
        return nullptr;
    }

} // namespace

void menuRun(const Menu& menu)
{
    bool exitNow = false;

    clearScreen();
    while (!exitNow)
    {
        printMenu(menu);
        const MenuItem* item = readSelection(menu);
        if (item == nullptr)
        {
            continue;
        }

        if (item->exit)
        {
            exitNow = true;
        }
        else if (item->action != nullptr)
        {
            printf("\nRunning %s\n", item->description);
            item->action();
            puts("---");
        }
    }
}
