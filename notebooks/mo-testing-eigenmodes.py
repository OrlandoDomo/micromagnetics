import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    from subprocess import run, PIPE, STDOUT
    from glob import glob
    from os import path
    from numpy import load
    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt

    return PIPE, Path, STDOUT, glob, load, np, path, pl, plt, run


@app.cell
def _(Path, np, pl):
    outputdir = Path("saf_eigenmodes.out")
    table_data = outputdir / "table.txt"
    time_data = np.loadtxt(table_data)
    time_df = pl.read_csv(table_data, separator='\t').rename({
        '# t (s)': 't',
        'mx ()': 'mx',
        'my ()': 'my',
        'mz ()': 'mz',
        }).with_columns(
            (pl.col("mx") - pl.col("mx").first()).alias('dmx'),
            (pl.col("my") - pl.col("my").first()).alias('dmy'),
            (pl.col("mz") - pl.col("mz").first()).alias('dmz'),
        )
    return outputdir, time_df


@app.cell
def _(plt, time_df):
    plt.plot(time_df['t']*1e9, time_df['dmx'], label='Mx')
    plt.plot(time_df['t']*1e9, time_df['dmy'], label='My')
    plt.plot(time_df['t']*1e9, time_df['dmz'], label='Mz')
    plt.legend()
    return


@app.cell
def _(np, time_df):
    dt = 4e-12
    fmax = 50e9
    dmx = time_df['dmx']
    dmy = time_df['dmy']
    dmz = time_df['dmz']
    spectrx = np.abs(np.fft.fft(dmx))
    spectry = np.abs(np.fft.fft(dmy))
    spectrz = np.abs(np.fft.fft(dmz))
    freq = np.linspace(0, 1/dt, len(dmz))
    return dt, fmax, freq, spectrx, spectry, spectrz


@app.cell
def _(fmax, freq, plt, spectrx, spectry, spectrz):
    plt.plot(freq/1e9, spectrx)
    plt.plot(freq/1e9, spectry)
    plt.plot(freq/1e9, spectrz)
    plt.xlim(0,fmax/1e9)
    plt.ylabel("Spectrum (a.u.)")
    plt.xlabel("Frequency (GHz)")
    plt.show()
    return


@app.cell
def _(PIPE, STDOUT, glob, load, outputdir, path, run):
    p = run(["mumax3-convert","-numpy", str(outputdir)+"/*.ovf"], stdout=PIPE, stderr=STDOUT)
    if p.returncode != 0:
        print(p.stdout.decode('UTF-8'))

    # read the numpy files (the converted ovf files)
    fields = {}
    for npyfile in glob(str(outputdir)+"/*.npy"):
        key = path.splitext(path.basename(npyfile))[0]
        if key == 'relaxed':
            relaxed_field = load(npyfile)
            continue
        fields[key] = load(npyfile)
    return (fields,)


@app.cell
def _(fields, freq, np):
    m = np.stack([fields[key] for key in sorted(fields.keys())])
    mz = m[:,0,2,:,:]
    mz_fft = np.fft.fft(mz, axis=0)

    # Select the the two modes
    mode1_idx = 7
    mode2_idx = 30
    mode3_idx = 43
    mode4_idx = 52
    mode5_idx = 66

    mode1_freq = freq[mode1_idx]
    mode2_freq = freq[mode2_idx]
    mode3_freq = freq[mode3_idx]
    mode4_freq = freq[mode4_idx]
    mode5_freq = freq[mode5_idx]

    mode1 = mz_fft[mode1_idx]
    mode2 = mz_fft[mode2_idx]
    mode3 = mz_fft[mode3_idx]
    mode4 = mz_fft[mode4_idx]
    mode5 = mz_fft[mode5_idx]
    print("Mode 1 frequency: %.2f GHz"%(mode1_freq/1e9))
    print("Mode 2 frequency: %.2f GHz"%(mode2_freq/1e9))
    print("Mode 3 frequency: %.2f GHz"%(mode3_freq/1e9))
    print("Mode 4 frequency: %.2f GHz"%(mode4_freq/1e9))
    print("Mode 5 frequency: %.2f GHz"%(mode5_freq/1e9))
    return (
        m,
        mode1,
        mode1_freq,
        mode2,
        mode2_freq,
        mode3,
        mode3_freq,
        mode4,
        mode4_freq,
        mode5,
        mode5_freq,
        mz,
    )


@app.cell
def _(
    fmax,
    freq,
    mode1_freq,
    mode2_freq,
    mode3_freq,
    mode4_freq,
    mode5_freq,
    plt,
    spectrx,
):
    # PLOT THE SPECTRUM
    plt.plot(freq/1e9, spectrx)
    plt.axvline(mode1_freq/1e9, lw=1, ls='--', c='gray')
    plt.axvline(mode2_freq/1e9, lw=1, ls='--', c='gray')
    plt.axvline(mode3_freq/1e9, lw=1, ls='--', c='gray')
    plt.axvline(mode4_freq/1e9, lw=1, ls='--', c='gray')
    plt.axvline(mode5_freq/1e9, lw=1, ls='--', c='gray')

    plt.xlim(0,fmax/1e9)
    plt.ylabel("Spectrum (a.u.)")
    plt.xlabel("Frequency (GHz)")
    plt.show()
    return


@app.cell
def _(mode1, mode2, mode3, mode4, mode5, mz, np, plt):
    # Plot the result
    plt.figure(figsize=(10,15))
    plt.subplot(1,3,1)
    plt.title("$m_z$")
    plt.imshow(mz[0])
    plt.subplot(1,3,2)
    plt.title("Mode 1")
    plt.imshow(np.abs(mode1)**2)
    plt.subplot(1,3,3)
    plt.title("Mode 2")
    plt.imshow(np.abs(mode2)**2)
    plt.subplot(2,3,1)
    plt.title("Mode 3")
    plt.imshow(np.abs(mode3)**2)
    plt.subplot(2,3,2)
    plt.title("Mode 4")
    plt.imshow(np.abs(mode4)**2)
    plt.subplot(2,3,3)
    plt.title("Mode 5")
    plt.imshow(np.abs(mode5)**2)
    plt.show()
    return


@app.cell
def _(dt, fmax, m, np, plt):
    dx = 3e-9
    # Select the x component
    nt, nc, nz, ny, nx = m.shape
    mx = m[:, 0, 0, ny//2, :]
    dmx_new = mx - mx[0:1, :]
    #mx = m[:,0,0,0,:]

    # Apply the two dimensional FFT
    mx_fft = np.fft.fft2(dmx_new)
    mx_fft = np.fft.fftshift(mx_fft)

    plt.figure(figsize=(10,6))

    # Show the intensity plot of the 2D FFT
    extent = [ -(2*np.pi)/(2*dx), (2*np.pi)/(2*dx), -1/(2*dt), 1/(2*dt)] # extent of k values and frequencies
    plt.imshow(np.abs(mx_fft)**2, extent=extent, aspect='auto', origin='lower', cmap="inferno")

    ## Plot the analytical derived dispersion relation
    #k = np.linspace(-2e8,2e8,1000)
    #freq_theory = A*gamma*k**2 /(np.pi*Ms) + gamma*Bz /(2*np.pi)
    #plt.plot(k,freq_theory,'r--',lw=1)
    #plt.axhline(gamma*Bz/(2*np.pi),c='g',ls='--',lw=1)

    plt.xlim([-2e8,2e8])
    plt.ylim([0,fmax])
    plt.ylabel("$f$ (Hz)")
    plt.xlabel("$k$ (1/m)")

    plt.show()
    return dx, mx, nt, nx, ny


@app.cell
def _(dt, dx, mx, np, nt, nx, plt):
    ddt = np.arange(nt) * dt
    ddx = (np.arange(nx) - (nx-1)/2) * dx

    ddmx = mx - mx[0:1, :]

    plt.figure(figsize=(10, 6))

    plt.pcolormesh(
        ddx * 1e9,
        ddt * 1e9,
        ddmx,
        shading="auto",
        cmap="RdBu_r",
        vmin=-0.003,
        vmax=0.003
    )

    plt.ylim(0.9, 1.5)

    plt.xlabel("x (nm)")
    plt.ylabel("Time (ns)")
    plt.colorbar(label=r"$\delta m_x$")
    plt.show()
    return


@app.cell
def _(dt, dx, m, np, nt, nx, ny, plt):
    dm = m[:, :, 0, ny//2, :].copy()

    dm -= dm.mean(axis=0, keepdims=True)

    # FFT over time and position, not components
    fft = np.fft.fft2(dm, axes=(0, 2))
    fft = np.fft.fftshift(fft, axes=(0, 2))

    # Sum power over magnetization components
    power = np.sum(np.abs(fft)**2, axis=1)

    k = 2*np.pi*np.fft.fftshift(
        np.fft.fftfreq(nx, d=dx)
    )

    f = np.fft.fftshift(
        np.fft.fftfreq(nt, d=dt)
    )

    power_db = 10*np.log10(
        power / power.max() + 1e-12
    )

    plt.figure(figsize=(10, 6))

    plt.pcolormesh(
        k, f/1e9, power_db,
        shading="auto",
        cmap="inferno",
        vmin=-50,
        vmax=0
    )

    plt.xlim(-5e8, 5e8)
    plt.ylim(0, 50)

    plt.xlabel(r"$k_x$ (rad/m)")
    plt.ylabel("Frequency (GHz)")
    plt.colorbar(label="Spectral power (dB)")

    plt.show()
    return f, power


@app.cell
def _(f, fmax, np, plt, power):
    from scipy.signal import find_peaks

    # Positive frequencies within excitation range
    mask = (f > 0) & (f <= fmax)

    frequ = f[mask]
    spectrum = power[mask].sum(axis=1)
    spectrum /= spectrum.max()

    spectrum_db = 10*np.log10(spectrum + 1e-12)

    # Detect resonance peaks
    peaks, properties = find_peaks(
        spectrum_db,
        prominence=5,
        height=-35
    )

    plt.figure(figsize=(12, 5))

    plt.plot(frequ/1e9, spectrum_db)
    plt.scatter(
        frequ[peaks]/1e9,
        spectrum_db[peaks],
        color="red"
    )

    for idx in peaks:
        plt.annotate(
            f"{frequ[idx]/1e9:.2f}",
            (frequ[idx]/1e9, spectrum_db[idx]),
            rotation=90
        )

    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Spectral power (dB)")
    plt.xlim(0, 50)
    plt.ylim(-50, 5)
    plt.show()

    print("Resonant frequencies (GHz):")
    print(frequ[peaks]/1e9)
    return (idx,)


@app.cell
def _(dt, idx, m, np, nt, plt):
    # Bottom layer: (nt, 3, ny, nx)
    ddm = m[:, :, 0, :, :].copy()

    # Remove static magnetization
    ddm -= ddm.mean(axis=0, keepdims=True)

    # Temporal Fourier transform
    fft_t = np.fft.rfft(ddm, axis=0)

    freq_t = np.fft.rfftfreq(nt, d=dt)

    # Frequencies of interest in GHz
    modes = [3.6, 14.7, 33.0]

    fig, axes = plt.subplots(
        len(modes), 3,
        figsize=(12, 4*len(modes))
    )

    for i, f_mode in enumerate(modes):

        iidx = np.argmin(
            np.abs(freq_t - f_mode*1e9)
        )

        amplitude = np.abs(fft_t[iidx])

        # Normalize across components
        amplitude /= amplitude.max()

        for j, component in enumerate(["x", "y", "z"]):

            im = axes[i, j].imshow(
                amplitude[j],
                origin="lower",
                cmap="inferno",
                vmin=0,
                vmax=1
            )

            axes[i, j].set_title(
                f"{freq_t[idx]/1e9:.2f} GHz - m{component}"
            )

            axes[i, j].axis("off")

    plt.tight_layout()
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
