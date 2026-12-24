# V14 domain-randomized unweighted SAC

V14 trains one SAC actor for swing-up and stabilization. It keeps the original
five-state observation:

`[theta, sin(alpha), cos(alpha), theta_dot, alpha_dot]`

The policy does not observe the randomized plant parameters and there is no
hybrid controller. At each training episode the simulator samples actuator
gain, directional dead zone, joint damping, static/dynamic friction, actuator
lag, and command delay. Randomization strength increases through a curriculum.

The V13 development fit is used only as the nominal center of those ranges.
The held-out V13 validation set remains untouched and was not used to tune V14.
V14 begins with a fresh policy and an empty replay buffer.

The Nano firmware is not changed by this simulation training package.
