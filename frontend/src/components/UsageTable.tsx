import { FC } from 'react';
import { components } from '../generated/openapi';

type Usage = components['schemas']['UsageModel'];

export const formatDuration = (seconds: number): string => {
  if (!seconds || seconds <= 0) return '0s';
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.round(seconds % 60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
};

const scaled = (value: number, units: [number, string][]): string => {
  if (!value || value <= 0) return `0 ${units[units.length - 1][1]}`;
  const [factor, unit] = units.find(([f]) => value * f >= 1) ?? units[units.length - 1];
  return `${Number((value * factor).toPrecision(3))} ${unit}`;
};

export const formatEnergy = (kwh: number): string =>
  scaled(kwh, [
    [1, 'kWh'],
    [1e3, 'Wh'],
    [1e6, 'mWh'],
  ]);

export const formatEmissions = (kg: number): string =>
  scaled(kg, [
    [1, 'kg CO₂eq'],
    [1e3, 'g CO₂eq'],
    [1e6, 'mg CO₂eq'],
  ]);

// energy and emissions only exist for the tasks codecarbon measured
const measured = (usage: Usage, value: string) =>
  usage.n_measured === 0 ? <span className="text-muted">—</span> : value;

export const UsageTable: FC<{ rows: Usage[]; label: string }> = ({ rows, label }) => {
  const total = rows.reduce<Usage>(
    (acc, row) => ({
      key: 'Total',
      n: acc.n + row.n,
      duration: acc.duration + row.duration,
      n_measured: acc.n_measured + row.n_measured,
      energy_kwh: acc.energy_kwh + row.energy_kwh,
      emissions_kg: acc.emissions_kg + row.emissions_kg,
    }),
    { key: 'Total', n: 0, duration: 0, n_measured: 0, energy_kwh: 0, emissions_kg: 0 },
  );
  if (rows.length === 0) return <em className="text-muted">No computation yet</em>;

  const line = (usage: Usage) => (
    <>
      <td>{usage.n}</td>
      <td>{formatDuration(usage.duration)}</td>
      <td>{measured(usage, formatEnergy(usage.energy_kwh))}</td>
      <td>{measured(usage, formatEmissions(usage.emissions_kg))}</td>
    </>
  );

  return (
    <>
      <table className="table table-sm align-middle mb-2">
        <thead>
          <tr>
            <th>{label}</th>
            <th>Tasks</th>
            <th>Compute time</th>
            <th>Energy</th>
            <th>Emissions</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key}>
              <td>{row.key}</td>
              {line(row)}
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr className="fw-bold">
            <td>Total</td>
            {line(total)}
          </tr>
        </tfoot>
      </table>
      <p className="text-muted small mb-0">
        {total.n_measured === 0
          ? 'Energy is not measured on this instance.'
          : `Energy and emissions are estimates (codecarbon), measured on ${total.n_measured} of ${total.n} tasks.`}
      </p>
    </>
  );
};
