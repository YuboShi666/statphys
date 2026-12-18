"""Examples in reduced units. No plotting dependency required."""
import numpy as np
import statphys as sp

shell = sp.microcanonical([0, 1, 2], 1, degeneracies=[1, 3, 1])
print("Shell entropy", shell.entropy)
grand = sp.grand_canonical([0, 2], [0, 1], temperature=1, mu=.5)
print("Mean particles", grand.mean_particles, sp.fermi_dirac(2, 1, mu=.5))
print("Bose and dilute limit", sp.bose_einstein(8, 1), sp.maxwell_boltzmann(8, 1))

walk = sp.random_walk(1000, paths=4000, dimensions=2, stride=100, seed=7)
free = sp.brownian(1000, dt=.01, paths=4000, dimensions=2, stride=100, seed=7)
print("Walk MSD / theory", sp.msd(walk.x)[-1]/1000)
print("Brownian MSD / theory", sp.msd(free.x)[-1]/(4*free.t[-1]))
run = sp.fast_langevin("underdamped", 0., linear=-1, dt=.01, steps=50000, seed=7)
print("Oscillator position correlation at lag 1", sp.autocorrelation(run.x)[100])

rates = [[0, 2, 1], [1, 0, 2], [2, 1, 0]]
p = sp.stationary(rates)
print("Steady currents", sp.currents(rates, p))
print("Entropy production rate", sp.entropy_production(rates, p))
print("Relaxation", sp.master_equation(rates, [1, 0, 0], [0, .5, 1, 10]))
