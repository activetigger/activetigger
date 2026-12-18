import { FC } from 'react';
import { formatDuration, formatEmissions, formatEnergy } from '../core/utils';
import { components } from '../generated/openapi';

type Usage = components['schemas']['UsageModel'];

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
