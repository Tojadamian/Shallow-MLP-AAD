%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Train network computing hidden layer size by double training
% Faithful MATLAB version based on Lab02-(MLPsentinel).pdf (slides 8-9).
% Requires: Deep Learning Toolbox (patternnet, train).
% If Deep Learning Toolbox is not installed, use TrainMLP_pure.m instead.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [net, rst, th] = TrainMLP(predictors, outputs, TrainRate, ValRate, TestRate, HidSize)
% Inputs:
%   predictors : matrix of size (n_features x n_samples), patterns in columns
%   outputs    : row vector of size (1 x n_samples), binary labels 0 or 1
%   TrainRate  : training percentage (e.g. 70)
%   ValRate    : validation percentage (e.g. 15)
%   TestRate   : test percentage (e.g. 15)
%   HidSize    : number of hidden neurons; if < 2, estimated automatically
%
% Outputs:
%   net : trained MATLAB patternnet object
%   rst : training record returned by train()
%   th  : decision threshold that maximizes F1 on output probabilities

trainFcn = 'trainscg';  % Scaled conjugate gradient backpropagation

if (HidSize < 2)
    % Initial training with an oversized hidden layer
    HidSize0 = 10;
    net0 = patternnet(HidSize0, trainFcn);
    net0.input.processFcns = {'removeconstantrows', 'mapminmax'};
    net0.divideFcn = 'dividerand';
    net0.divideMode = 'sample';
    net0.divideParam.trainRatio = TrainRate / 100;
    net0.divideParam.valRatio = ValRate / 100;
    net0.divideParam.testRatio = TestRate / 100;
    net0.performFcn = 'crossentropy';
    net0.plotFcns = {'plotperform', 'plottrainstate', 'ploterrhist', ...
        'plotconfusion', 'plotroc'};
    [net0, ~] = train(net0, predictors, outputs);
    net0.outputConnect = [1 0];

    % Compute hidden-layer output covariance and keep 90% squared-eigenvalue energy
    aux1 = net0(predictors);
    aux2 = mean(aux1, 2);
    aux3 = aux1 - aux2;
    Maux = (aux3 * aux3') / size(aux3, 2);
    lambda2 = sort(abs(eig(Maux)).^2, 'descend');
    denom = sum(lambda2);
    if denom == 0
        HidSize = 2;
    else
        idx = 1;
        energy_th = 0.9;
        while (idx < length(lambda2))
            Q = sum(lambda2(1:idx)) / denom;
            if (Q > energy_th)
                break;
            else
                idx = idx + 1;
            end
        end
        HidSize = max([idx 2]);
    end
end

% Retrain with the final hidden layer size
net = patternnet(HidSize, trainFcn);
net.input.processFcns = {'removeconstantrows', 'mapminmax'};
net.divideFcn = 'dividerand';
net.divideMode = 'sample';
net.divideParam.trainRatio = TrainRate / 100;
net.divideParam.valRatio = ValRate / 100;
net.divideParam.testRatio = TestRate / 100;
net.performFcn = 'crossentropy';
net.plotFcns = {'plotperform', 'plottrainstate', 'ploterrhist', ...
    'plotconfusion', 'plotroc'};
[net, rst] = train(net, predictors, outputs);

% Compute threshold on output probabilities that maximizes F1 (PDF baseline)
y0 = net(predictors);
delta = 0.1;
ths = delta:delta:1;
Fcurve = nan(1, length(ths));
for k = 1:length(ths)
    t = ths(k);
    % Encode (target, pred) pairs: 3=TP, 1=FN, 2=FP
    aux = outputs + 2 * (y0 > t);
    TP = sum(aux == 3);
    FN = sum(aux == 1);
    FP = sum(aux == 2);
    p = TP / (TP + FP);
    r = TP / (TP + FN);
    Fcurve(k) = 2 * p * r / (p + r);
end
if all(isnan(Fcurve))
    th = 0.5;
else
    [~, k0] = max(Fcurve);
    th = ths(k0);
end
end
