#include "check.h"
#include "track.h"

int main() {
    // from 0 moving right reaches food at 3 in 3 steps
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false; int p = 0;
        for (int s = 0; s < 3; ++s) p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    // from 6 moving left reaches food at 3
    {
        Track t = track_make(7, 3, 6);
        float r = 0; bool d = false; int p = 6;
        for (int s = 0; s < 3; ++s) p = track_step(t, 0, r, d);
        CHECK(p == 3); CHECK(d);
    }
    // edge clamp: at 0 moving left stays 0, no reward
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false;
        int p = track_step(t, 0, r, d);
        CHECK(p == 0); CHECK(!d); CHECK_NEAR(r, 0.0, 1e-6);
    }
    // one step right from 2 -> food at 3
    {
        Track t = track_make(7, 3, 2);
        float r = 0; bool d = false;
        int p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    REPORT();
}
