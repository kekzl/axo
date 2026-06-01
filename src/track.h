#pragma once

// 1D-Strecke mit Futter an fester Zelle. Aktion 0=links, 1=rechts.
struct Track {
    int length;   // L Zellen (0..length-1)
    int food;     // Futter-Zelle
    int pos;      // aktuelle Agentenposition
};

Track track_make(int length, int food_cell, int start);

// Führt eine Aktion aus (0=links, 1=rechts), clampt an den Rändern.
// Setzt reward = 1.0 wenn die neue Position == food (dann done=true), sonst 0.0/false.
// Gibt die neue Position zurück.
int track_step(Track& t, int action, float& reward, bool& done);
