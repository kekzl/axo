#include "track.h"

Track track_make(int length, int food_cell, int start) {
    Track t; t.length = length; t.food = food_cell; t.pos = start;
    return t;
}

int track_step(Track& t, int action, float& reward, bool& done) {
    int delta = (action == 1) ? 1 : -1;
    int np = t.pos + delta;
    if (np < 0) np = 0;
    if (np > t.length - 1) np = t.length - 1;
    t.pos = np;
    if (t.pos == t.food) { reward = 1.0f; done = true; }
    else                 { reward = 0.0f; done = false; }
    return t.pos;
}
