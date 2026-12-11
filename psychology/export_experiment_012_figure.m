function export_experiment_012_figure(outfile)
% Export the direct depressed brake figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '012-direct-depressed-brake.png');
end

export_experiment_004_figure(outfile);
end
