declare module "plotly.js-dist-min" {
  const Plotly: unknown;
  export default Plotly;
}

declare module "react-plotly.js/factory" {
  import type { ComponentType } from "react";
  export interface PlotParams {
    data: Array<Record<string, unknown>>;
    layout: Record<string, unknown>;
    config?: Record<string, unknown>;
    style?: React.CSSProperties;
    useResizeHandler?: boolean;
    className?: string;
  }
  export default function createPlotlyComponent(plotly: unknown): ComponentType<PlotParams>;
}
