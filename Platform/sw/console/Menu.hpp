#pragma once

#include <stddef.h>

// ============================================================================
// Menu
// ============================================================================
struct MenuItem
{
    char selection;
    const char* description;
    void (*action)();
    bool exit;
};

struct Menu
{
    const char* title;
    const char* prompt;
    const MenuItem* items;
};

void menuRun(const Menu& menu);
