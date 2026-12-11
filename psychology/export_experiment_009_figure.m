function export_experiment_009_figure(outfile)
% Export the priors-shape-mobilization figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '009-priors-shape-mobilization.png');
end

export_experiment_004_figure(outfile);
end
