function export_experiment_007_figure(outfile)
% Export the softened felt-energy damping figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '007-softened-felt-energy-damping.png');
end

export_experiment_004_figure(outfile);
end
