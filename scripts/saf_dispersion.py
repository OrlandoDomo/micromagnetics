import time
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from pathlib import Path
from subprocess import run, PIPE, STDOUT

def run_script(
  script_name: str = 'saf_eigenmodes',
  d: int = 150
):

  D = d
  Ms = 260
  T = 0
  dmi = 1.0
  Ku = 0.08
  rkky = 1.5
  alpha = 1e-3
  sim_time = 5e-9
  fmax = 50e9
  dt = 1/(5*fmax)
  B0 = 1e-3

  scriptfile = Path(f'{script_name}.txt')

  with open(Path('saf_eigen_tmpl.txt'), 'r') as file:
    SAF_SCRIPT = file.read()

  with open(scriptfile, 'w') as f:
    f.write(SAF_SCRIPT.format(
      Msat=Ms,
      D=d,
      T=T,
      DMI=dmi,
      Ku=Ku,
      rkky=rkky,
      alpha=alpha,
      fmax=fmax,
      dt=dt,
      B0=B0,
      sim_time=sim_time,
    ))

  start_time = time.time()
  #run(["mumax3","-f",scriptfile], stdout=PIPE, stderr=STDOUT)
  sim_time = time.time() - start_time

  outputdir = Path(f"{script_name}.out")
  table_data = outputdir / "table.txt"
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

def spectrum_analysis(
  time_df,
  dt=4e-12,
  fmax=50e9
  ):

  fig, axes = plt.subplots(1, 2, figsize=(14, 6))

  ax_mag, ax_freq = axes[0], axes[1]

  ax_mag.plot(time_df['t']*1e9, time_df['dmx'], label=r'$M_x$')
  ax_mag.plot(time_df['t']*1e9, time_df['dmy'], label=r'$M_y$')
  ax_mag.plot(time_df['t']*1e9, time_df['dmz'], label=r'$M_z$')
  ax_mag.legend()
  ax_mag.set_xlabel("Time (ns)")
  ax_mag.set_ylabel("Magnetization")

  dmx = time_df['dmx']
  dmy = time_df['dmy']
  dmz = time_df['dmz']
  spectrx = np.abs(np.fft.fft(dmx))
  spectry = np.abs(np.fft.fft(dmy))
  spectrz = np.abs(np.fft.fft(dmz))
  freqs = np.linspace(0, 1/dt, len(dmz))

  ax_freq.plot(freqs/1e9, spectrx, label=r'$F_x$')
  ax_freq.plot(freqs/1e9, spectry, label=r'$F_y$')
  ax_freq.plot(freqs/1e9, spectrz, label=r'$F_z$')
  ax_freq.set_xlim(0,fmax/1e9)
  ax_freq.legend()
  ax_freq.set_ylabel("Spectrum (a.u.)")
  ax_freq.set_xlabel("Frequency (GHz)")
  
  fig.savefig('test.png')
  #return fig

def main():

  outputdir, time_df = run_script()

  spectrum_analysis(time_df)

if __name__ == '__main__':
  main()