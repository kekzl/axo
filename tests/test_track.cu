#include "check.h"
#include "track.h"

int main() {
    // von 0 nach rechts erreicht Futter bei 3 in 3 Schritten
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false; int p = 0;
        for (int s = 0; s < 3; ++s) p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    // von 6 nach links erreicht Futter bei 3
    {
        Track t = track_make(7, 3, 6);
        float r = 0; bool d = false; int p = 6;
        for (int s = 0; s < 3; ++s) p = track_step(t, 0, r, d);
        CHECK(p == 3); CHECK(d);
    }
    // Rand-Clamp: an 0 nach links bleibt 0, keine Belohnung
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false;
        int p = track_step(t, 0, r, d);
        CHECK(p == 0); CHECK(!d); CHECK_NEAR(r, 0.0, 1e-6);
    }
    // ein Schritt rechts von 2 -> Futter bei 3
    {
        Track t = track_make(7, 3, 2);
        float r = 0; bool d = false;
        int p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    REPORT();
}
