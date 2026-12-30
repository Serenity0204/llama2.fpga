#pragma once

#include <stddef.h>

struct MenuItem
{
    char selection;
    const char* description;
    void (*action)();
};

struct Menu
{
    const char* title;
    const char* prompt;
    const MenuItem* items;
};

void menuRun(const Menu& menu);
