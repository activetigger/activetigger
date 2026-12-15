import { FC } from 'react';
import {
  VictoryAxis,
  VictoryChart,
  VictoryLegend,
  VictoryLine,
  VictoryScatter,
  VictoryTheme,
} from 'victory';
import { QuickModelHistoryPoint } from '../../types';

const SERIES = [
  { key: 'train', label: 'Train', color: '#0072B2', symbol: 'circle' },
  { key: 'test', label: 'Internal validation', color: '#D55E00', symbol: 'triangleUp' },
  { key: 'cv10', label: 'CV10', color: '#009E73', symbol: 'square' },
] as const;

interface QuickModelHistoryChartProps {
  history: QuickModelHistoryPoint[];
  metric?: string;
}

// evolution of a score across the retrainings, by number of tags
export const QuickModelHistoryChart: FC<QuickModelHistoryChartProps> = ({
  history,
  metric = 'f1_macro',
}) => {
  const series = SERIES.map((s) => ({
    ...s,
    data: history
      .map((point, i) => ({ x: point.n_tags ?? i + 1, y: point[s.key]?.[metric] }))
      .filter((d): d is { x: number; y: number } => typeof d.y === 'number')
      .sort((a, b) => a.x - b.x),
  })).filter((s) => s.data.length > 0);

  if (history.length < 2 || series.length === 0)
    return (
      <div className="alert alert-info m-3">
        The evolution will be displayed once the model has been retrained at least once
      </div>
    );

  return (
    <VictoryChart
      theme={VictoryTheme.material}
      domain={{ y: [0, 1] }}
      domainPadding={{ x: 20 }}
      width={1000}
      height={400}
    >
      <VictoryAxis
        label="Number of annotations used"
        tickFormat={(t: number) => (Number.isInteger(t) ? t : '')}
        style={{ axisLabel: { padding: 30 } }}
      />
      <VictoryAxis dependentAxis label={metric} style={{ axisLabel: { padding: 40 } }} />
      {series.map((s) => (
        <VictoryLine
          key={`line-${s.key}`}
          data={s.data}
          style={{ data: { stroke: s.color, strokeWidth: 2 } }}
        />
      ))}
      {series.map((s) => (
        <VictoryScatter
          key={`scatter-${s.key}`}
          data={s.data}
          size={4}
          symbol={s.symbol}
          style={{ data: { fill: s.color } }}
        />
      ))}
      <VictoryLegend
        x={100}
        y={0}
        orientation="horizontal"
        gutter={20}
        data={series.map((s) => ({ name: s.label, symbol: { fill: s.color, type: s.symbol } }))}
      />
    </VictoryChart>
  );
};
