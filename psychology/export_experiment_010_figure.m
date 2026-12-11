function export_experiment_010_figure(outfile)
% Export the asymmetric mobilization priors figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '010-asymmetric-mobilization-priors.png');
end

export_experiment_004_figure(outfile);
end
