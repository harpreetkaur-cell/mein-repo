% Concatenate the OpenFOAM time series of the unforced turbulent BRS case
% into one CSV per signal (columns: time, value), like data/Laminar.
%
% The raw data are split into 5 time windows (folders 0, 0.055, 0.11, 0.16, 0.21).
% Each window starts with the last time step of the previous one, so
% duplicated time steps are dropped.

srcDir = 'C:\Users\malke\OneDrive\Unizeug\ba_thesis\BRS_unforced_turbulent_data';
dstDir = 'data/BRS_unforced';
signals = {'heatRelease', 'volFieldValue.dat'; ...
           'velocityRef1', 'surfaceFieldValue.dat'};

if ~isfolder(dstDir); mkdir(dstDir); end

for s = 1:size(signals, 1)
    windows = dir(fullfile(srcDir, signals{s,1}));
    windows = windows([windows.isdir] & ~ismember({windows.name}, {'.', '..'}));
    [~, order] = sort(str2double({windows.name}));   % sort by start time
    windows = windows(order);

    data = zeros(0, 2);
    for w = 1:numel(windows)
        part = readmatrix(fullfile(srcDir, signals{s,1}, windows(w).name, signals{s,2}), ...
            'FileType', 'text', 'CommentStyle', '#');
        if ~isempty(data)
            part = part(part(:,1) > data(end,1), :);   % drop overlapping time steps
        end
        data = [data; part]; %#ok<AGROW>
    end

    writematrix(data, fullfile(dstDir, [signals{s,1} '.csv']));
end
