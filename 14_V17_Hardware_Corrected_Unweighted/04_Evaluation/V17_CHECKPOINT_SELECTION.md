# V17 checkpoint selection

V17 was trained only to step 50,000 because performance was non-monotonic. Step 20,000 improved capture, step 30,000 regressed, step 40,000 recovered, and step 50,000 produced the strongest nominal result.

| Checkpoint | Trials | Swing-up | Mean balance | Theta-limit termination |
| --- | ---: | ---: | ---: | ---: |
| 20k nominal | 100 | 100% | 1.87 s | 13% |
| 40k nominal | 100 | 100% | 2.63 s | 6% |
| 50k nominal | 100 | 100% | 3.67 s | 5% |
| 40k randomized | 50 | 98% | 1.06 s | 30% |
| 50k randomized | 50 | 100% | 0.85 s | 20% |

Step 50,000 is selected for staged hardware validation. Its randomized theta-limit rate prevents direct full-power deployment.
