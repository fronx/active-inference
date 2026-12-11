% Profile the psychology simulation to identify performance bottlenecks.
% Saves results to measurements/ with timestamps.

addpath('spm12');
addpath('spm12/toolbox/DEM');
addpath('psychology');

N = 48;
beliefPrior = [1.0; 0.5; 0.3];
M2V = 2;
M1V = 4;

% --- Wall-clock timing ---
fprintf('\n=== Wall-clock timing (3 runs) ===\n');
times = zeros(1, 3);
for r = 1:3
    tic;
    DEM = dem_psychology_core(N, beliefPrior, M2V, M1V);
    times(r) = toc;
    fprintf('  Run %d: %.3f s\n', r, times(r));
end
median_time = median(times);
fprintf('  Median: %.3f s\n', median_time);

% --- Octave profiler ---
fprintf('\n=== Profiling with Octave profiler ===\n');
profile on;
DEM = dem_psychology_core(N, beliefPrior, M2V, M1V);
profile off;

data = profile('info');

% sort by total time descending
[~, idx] = sort(-[data.FunctionTable.TotalTime]);
sorted = data.FunctionTable(idx);

% save profiling results
timestamp = strftime('%Y%m%d_%H%M%S', localtime(time()));
outfile = fullfile('measurements', ['profile_' timestamp '.txt']);
fid = fopen(outfile, 'w');

fprintf(fid, 'Psychology Simulation Profile\n');
fprintf(fid, 'Date: %s\n', strftime('%Y-%m-%d %H:%M:%S', localtime(time())));
fprintf(fid, 'N=%d, M2V=%g, M1V=%g\n', N, M2V, M1V);
fprintf(fid, 'Median wall-clock: %.3f s\n\n', median_time);

fprintf(fid, '%-45s %8s %8s %10s\n', 'Function', 'Calls', 'Time(s)', 'Time(%)');
fprintf(fid, '%s\n', repmat('-', 1, 75));

total_time = sorted(1).TotalTime;
for i = 1:min(40, length(sorted))
    f = sorted(i);
    pct = 100 * f.TotalTime / total_time;
    fprintf(fid, '%-45s %8d %8.4f %9.1f%%\n', ...
        f.FunctionName, f.NumCalls, f.TotalTime, pct);
end

fclose(fid);

% also print to console
fprintf('\n%-45s %8s %8s %10s\n', 'Function', 'Calls', 'Time(s)', 'Time(%)');
fprintf('%s\n', repmat('-', 1, 75));
for i = 1:min(30, length(sorted))
    f = sorted(i);
    pct = 100 * f.TotalTime / total_time;
    fprintf('%-45s %8d %8.4f %9.1f%%\n', ...
        f.FunctionName, f.NumCalls, f.TotalTime, pct);
end

fprintf('\nProfile saved to: %s\n', outfile);
