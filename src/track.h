#pragma once

// 1D track with food at a fixed cell. Action 0=left, 1=right.
struct Track {
    int length;   // L cells (0..length-1)
    int food;     // food cell
    int pos;      // current agent position
};

Track track_make(int length, int food_cell, int start);

// Performs an action (0=left, 1=right), clamps at the edges.
// Sets reward = 1.0 if the new position == food (then done=true), otherwise 0.0/false.
// Returns the new position.
int track_step(Track& t, int action, float& reward, bool& done);
