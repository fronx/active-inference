function export_experiment_011_figure(outfile)
% Export the prior-bias gain figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '011-prior-bias-gain.png');
end

export_experiment_004_figure(outfile);
end
