function export_experiment_014_figure(outfile)
% Export the prior-imbalance brake figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '014-prior-imbalance-brake.png');
end

export_experiment_004_figure(outfile);
end
