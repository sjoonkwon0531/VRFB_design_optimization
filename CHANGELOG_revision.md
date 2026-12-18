v4.2 (submitted to Journal of Energy Storage) → release v2.0-revision (major revision, EST-D-26-17079), corrected model "v7":
(1) four code corrections in sim6.py (sub-minute depth-of-discharge unit, import-first during events, end-of-year event clipping, auxiliary-load index clipping); the submitted file is kept as code/sim6_submitted.py;
(2) design space extended from 136 to 276 designs (Li-ion-only 5–10 h; Li-ion/Li-ion partitions; Li-ion/VRFB hybrids with 1–4 h Li-ion and 2–8 h VRFB at 0.3–0.7P);
(3) selection on training realizations 0–4, screening on held-out realizations 5–39, validation on 300 new realizations 40–339;
(4) stress tests extended to 22 conditions plus 10- and 35-realization cases (power derating, VRFB efficiency and cold, unannounced events, initial state of charge);
(5) new event-duration study (maximum event length 8, 10, 12 h; 2,720 training runs and 25 held-out realizations);
(6) aggregation (K), discount rate, Li-ion augmentation and residual value, PV size, site-specific PV and facility size sensitivities;
(7) thermal, climate and cooling-capacity study, χ_E/χ_P/χ_R validation, χ_T scenario grid (14,400 cells) and LP benchmark recomputed with the corrected model;
(8) headline comparison changed to the 7 h Li-ion bank at f = 0.6 versus the 3 h Li-ion + 4 h VRFB hybrid at 0.5P.
Outputs of the submitted version are kept in archive/submitted_v4.2/.
