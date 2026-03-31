function export_experiment_008_figure(outfile)
% Export the activation-buffered vitality figure for the docs.

if nargin < 1 || isempty(outfile)
    outfile = fullfile('docs', 'experiments', 'assets', '008-activation-buffered-vitality.png');
end

export_experiment_004_figure(outfile);
end
