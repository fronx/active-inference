function export_experiment_013_figure(outfile)
% Export the fatigue-prior decoupling figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '013-fatigue-prior-decoupling.png');
end

export_experiment_004_figure(outfile);
end
