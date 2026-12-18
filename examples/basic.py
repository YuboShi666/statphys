"""Building blocks for the teaching guide. See docs/_support/lessons.py for provenance.

The small examples use explicit loops so that a reader can change one step.
Use the native solvers for production. All arrays use reduced units.
"""
import numpy as np
import statphys as sp


def direct_path(rates, end, seed):
    """Start at zero. Rows give outgoing rates with a zero diagonal."""
    rng = np.random.default_rng(seed)
    rates = np.asarray(rates, float)
    times, states = [0.], [0]
    while True:
        row = rates[states[-1]]
        total = row.sum()
        if total == 0:
            break
        t = times[-1] + rng.exponential(1/total)
        if t >= end:
            break
        times.append(t)
        states.append(rng.choice(len(row), p=row/total))
    return sp.JumpPath(np.array(times), np.array(states), end, len(rates))


def free_paths(frames, dt, diffusion, paths, seed):
    """Each update spans one saved interval. Return (time, paths, xy)."""
    bath = sp.noise.Wiener(seed)
    x = np.zeros((frames + 1, paths, 2))
    for i in range(frames):
        dw = bath.increment(dt, x[i].shape)
        x[i+1] = x[i] + np.sqrt(2*diffusion)*dw
    return x


def baoab(force, x, v, dt, steps, mass, drag, temp, seed):
    """Yield every full state, including time zero. The force is autonomous."""
    rng = np.random.default_rng(seed)
    decay = np.exp(-drag*dt/mass)
    kick = np.sqrt(-np.expm1(-2*drag*dt/mass)*temp/mass)
    yield x, v
    for _ in range(steps):
        v = v + dt*force(x)/(2*mass)
        x = x + dt*v/2
        v = decay*v + kick*rng.standard_normal(x.shape)
        x = x + dt*v/2
        v = v + dt*force(x)/(2*mass)
        yield x, v


def pinned_ring():
    spring = sp.SpringNetwork.ring(coupling=1., pinning=1.)
    x0 = np.zeros(4096)
    states = baoab(lambda x: spring(0., x), x0, x0, .02, 1000, 1., 1., 1., 42)
    x2, neighbor = sp.OnlineMoments(), sp.OnlineMoments()
    for i, (x, v) in enumerate(states):
        if i > 500 and (i-500) % 50 == 0:
            x2.update(np.mean(x*x))
            neighbor.update(np.mean(x*np.roll(x, 1)))
    return neighbor.mean, x2.mean


def wave_frames(temp=.0005):
    i = np.arange(160)
    left = np.exp(-.5*((i-44)/10)**2)
    right = .85*np.exp(-.5*((i-116)/12)**2)
    spring = sp.SpringNetwork.ring()
    states = baoab(lambda x: spring(0., x), left+right, np.gradient(right-left),
                   .15, 480, 1., .012, temp, 78)
    return np.array([x for k, (x, v) in enumerate(states) if k % 8 == 0])


def ou(samples, paths, dt, rate, seed):
    """Exact Ornstein–Uhlenbeck recursion with unit stationary variance."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((paths, samples))
    x = np.empty((samples, paths))
    x[0] = z[:, 0]
    a = np.exp(-rate*dt)
    b = np.sqrt(-np.expm1(-2*rate*dt))
    for i in range(1, samples):
        x[i] = a*x[i-1] + b*z[:, i]
    return x


def geometric():
    method = sp.integrators.Milstein()
    bath = sp.noise.Wiener(8)
    x, dt = np.ones(4096), .005
    for i in range(400):
        x = method.step(x, t=i*dt, dt=dt, dW=bath.increment(dt, x.shape),
                        drift=lambda t, x: .2*x, diffusion=lambda t, x: .4*x,
                        diffusion_dx=lambda t, x: .4)
    return x


def embedded_bath():
    """State columns are position, velocity and two auxiliary forces."""
    tau = np.array([.1, 1.])
    weight = np.array([.4, .6])/tau
    A = np.zeros((4, 4))
    A[0, 1] = 1
    A[1] = [-1, 0, 1, 1]
    A[2:, 1] = -weight
    A[2:, 2:] = np.diag(-1/tau)
    B = np.zeros((4, 2))
    B[2:] = np.diag(np.sqrt(2*weight/tau))
    F, shift, Q = sp.linear_transition(A, B, dt=10*.05)
    L = np.linalg.cholesky(Q)
    rng = np.random.default_rng(71)
    y = np.zeros((2048, 4))
    y[:, 0] = 1
    y[:, 2:] = rng.normal(size=(len(y), 2))*np.sqrt(weight)
    for _ in range(40):
        y = y @ F.T + shift + rng.standard_normal(y.shape) @ L.T
    return y[:, 0]


def gaussian_chain():
    rng = np.random.default_rng(23)
    x, samples, accepted = 0., [], 0
    for i in range(11000):
        y = x + rng.normal(scale=1.5)
        log_ratio = .5*(x*x - y*y)
        # -Exp(1) has the law of log(U) for a uniform U.
        if log_ratio >= 0 or -rng.exponential() < log_ratio:
            x = y
            if i >= 1000:
                accepted += 1
        if i >= 1000:
            samples.append(x)
    return np.array(samples), accepted/len(samples)


def xy_steps(model, initial, temp, dt, steps, burn, stride, seed):
    """Euler dynamics at unit friction. Use a static cone and positive kBT."""
    theta = initial.copy()
    bath = sp.noise.Wiener(seed)
    stepper = sp.integrators.EulerMaruyama()
    force = model.torque(theta)
    stats = [sp.OnlineMoments() for _ in range(3)]
    for i in range(1, burn+steps+1):
        raw = stepper.step(theta, drift=force, diffusion=np.sqrt(2*temp),
                           dt=dt, dW=bath.increment(dt, theta.shape))
        delta = raw - theta
        theta = sp.boundary.periodic(raw, 0., 2*np.pi)
        new = model.torque(theta)
        if i > burn:
            # Log forward/reverse Gaussian step ratio per site and unit time.
            ds = (force+new)*(.5*delta + .25*dt*(new-force))
            stats[2].update(ds.mean()/(temp*dt))
            if (i-burn) % stride == 0:
                stats[0].update(sp.observables.phase_order(theta))
                stats[1].update(np.abs(sp.vortex_charge(theta)).mean())
        force = new
    return theta, np.array([s.mean for s in stats])


def ring_rates(a):
    """Unit backward rate and clockwise rate a. Use uniform stationarity."""
    rates = np.array([[0, a, 1], [1, 0, a], [a, 1, 0]], float)
    flux = rates/3
    current = flux-flux.T
    i, j = np.triu_indices(3, k=1)
    entropy = np.sum(current[i, j]*np.log(flux[i, j]/flux[j, i]))
    return current, entropy


def tilted_counts():
    """This reduction requires homogeneous clockwise and reverse rates."""
    j, time = 3.5, 20.
    s = np.log((j + np.sqrt(j*j+8))/4)
    up, down = 2*np.exp(s), np.exp(-s)
    rng = np.random.default_rng(483)
    net = rng.poisson(up*time, 12000) - rng.poisson(down*time, 12000)
    log_weight = -s*net + time*(up+down-3)
    return sp.importance_probability(net/time >= j, log_weight)


def analyze(x, dt):
    from scipy.signal import welch
    y = x - x.mean()
    cov = np.array([np.mean(y[:len(y)-k]*y[k:]) for k in range(4)])
    freq, power = welch(x, fs=1/dt, nperseg=512)
    # Use a common denominator for the initial monotone sequence.
    n = len(y)
    spectrum = np.fft.rfft(y, 2*n)
    ac = np.fft.irfft(abs(spectrum)**2, 2*n)[:n]
    pairs = (ac[:2*(n//2)]/ac[0]).reshape(-1, 2).sum(axis=1)
    pairs = np.minimum.accumulate(pairs)
    ess = n/(2*pairs[pairs > 0].sum()-1)
    return cov/cov[0], freq, power, ess


def diffusion_scan():
    seeds = iter(sp.random.spawn_seeds(3*12, seed=24))
    for D in (.5, 1., 2.):
        draws = []
        for _ in range(12):
            path = sp.brownian(100, dt=.01, diffusion=D, paths=256,
                               stride=100, seed=next(seeds))
            dx = path.x[-1, :, 0] - path.x[0, :, 0]
            draws.append(np.mean(dx**2)/(2*path.t[-1]))
        yield D, np.mean(draws), np.std(draws, ddof=1)/np.sqrt(len(draws))


def wolff(spins, temperature, rng):
    """Flip one cluster on a square periodic lattice with J = 1."""
    p = -np.expm1(-2/temperature)
    n = len(spins)
    start = tuple(rng.integers(n, size=2))
    cluster, pending = {start}, [start]
    while pending:
        i, j = pending.pop()
        for u, v in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
            site = (u % n, v % n)
            if site not in cluster and spins[site] == spins[start] and rng.random() < p:
                cluster.add(site)
                pending.append(site)
    for site in cluster:
        spins[site] *= -1


def energy_points():
    temps = [1.9, 2.1, 2.3, 2.5]
    for T, rng in zip(temps, sp.random.streams(len(temps), seed=7)):
        initial = rng.choice([-1, 1], size=(8, 8))
        r = sp.sample_ising(initial, T, samples=2000, burn_in=500,
                            algorithm="wolff", seed=rng)
        energy = r.energy/initial.size
        blocks = energy.reshape(-1, 100).mean(axis=1)
        yield T, blocks.mean(), blocks.std(ddof=1)/np.sqrt(len(blocks))


def cone_torque(theta, angle):
    """Unit coupling, no drive, periodic square grid. Angle is the full aperture."""
    total = np.zeros_like(theta)
    # Right, up, left, down. The first array axis grows downward.
    for d, (axis, shift) in enumerate(((1, -1), (0, 1), (1, 1), (0, -1))):
        neighbor = np.roll(theta, shift, axis=axis)
        offset = sp.boundary.periodic(d*np.pi/2 - theta, -np.pi, np.pi)
        visible = (angle == 360) | (abs(offset) < np.deg2rad(angle/2)*(1-1e-15))
        total += visible*np.sin(neighbor - theta)
    return total


def colloid_msd(seed):
    """Left-point propulsion and independent translational and angular diffusion."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2*np.pi, 2048)
    bath = sp.noise.Wiener(rng)
    x = np.zeros((len(angle), 2))
    dt, msd = .02, []
    for step in range(1, 501):
        heading = np.column_stack((np.cos(angle), np.sin(angle)))
        x += 3.1*heading*dt + np.sqrt(2*.31)*bath.increment(dt, x.shape)
        angle += np.sqrt(2*(2/3.9))*bath.increment(dt, angle.shape)
        if step in (50, 100, 200, 300, 400, 500):
            msd.append(np.mean(np.sum(x*x, axis=1)))
    return np.array(msd)


def motor_fano(n, seed):
    """A uniform motor has two state-independent rates, in turns per jump."""
    rng = np.random.default_rng(seed)
    turns = np.zeros(4096)
    for i in range(len(turns)):
        time = 0.
        while True:
            time += rng.exponential(1/3)
            if time > 40:
                break
            turns[i] += (1 if rng.random() < 2/3 else -1)/n
    return turns.var(ddof=1)/turns.mean()


if __name__ == "__main__":
    print("Neighbor product and position variance", pinned_ring())
    print("Diffusion estimates", list(diffusion_scan()))
    print("Gaussian acceptance", gaussian_chain()[1])


def embedded_energy(model, theta, phi):
    """Shi et al., arXiv:2505.05246v5, Eq. (2), summed over outgoing bonds."""
    if model.driven:
        raise ValueError("use a static XY model")
    bonds = model.bonds(theta)
    energy = 0.
    for d, (axis, shift) in enumerate(((1, -1), (0, 1), (1, 1), (0, -1))):
        neighbor = np.roll(theta, shift, axis)
        pair = np.cos(theta-neighbor) + np.cos(phi-neighbor)
        energy -= np.sum(bonds[..., d]*pair)
    return energy


def mirror_delta(model, theta, site, proposal):
    """Evaluate the cross terms in Eq. (6) explicitly. Use tiny grids only."""
    trial = theta.copy()
    trial[site] = proposal % (2*np.pi)
    return .5*(embedded_energy(model, trial, theta+np.pi)
               - embedded_energy(model, theta, trial+np.pi))


def glauber_loop(model, temperature, sweeps, delta, seed, increment=mirror_delta):
    """A transparent random-site loop with an interchangeable energy increment."""
    rng = np.random.default_rng(seed)
    theta = model.initial_state("ordered")
    trace = []
    for _ in range(sweeps):
        for _ in range(theta.size):
            site = np.unravel_index(rng.integers(theta.size), theta.shape)
            proposal = (theta[site] + rng.uniform(-delta, delta)) % (2*np.pi)
            de = increment(model, theta, site, proposal)
            probability = .5*(1-np.tanh(de/(2*temperature)))
            if rng.random() < probability:
                theta[site] = proposal
        trace.append(sp.observables.phase_order(theta))
    return theta, np.array(trace)
