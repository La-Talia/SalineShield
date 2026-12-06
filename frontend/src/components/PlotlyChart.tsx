import Plotly from "plotly.js-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";

const createFn =
  (createPlotlyComponent as unknown as { default?: typeof createPlotlyComponent }).default ??
  createPlotlyComponent;
const plotlyLib = (Plotly as unknown as { default?: unknown }).default ?? Plotly;

const PlotlyChart = createFn(plotlyLib);

export default PlotlyChart;
