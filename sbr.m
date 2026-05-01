function SBR = sbr(Xtrain, Ytrain, pre_Xtrain, pre_Ytrain, num_clusters, s)

    [M, N] = size(Xtrain);
    ratio_MCS = 0.8;
    Q = floor(M * ratio_MCS);
    % iter = 1; 
    A_max = 10; 
    fold = 5; 
    vector = zeros(s, N);  
        for j = 1:s
            perm = randperm(M);
            Xcal_train = Xtrain(perm(1:Q), :);
            Ycal_train = Ytrain(perm(1:Q));

            CV = plscvfold(Xcal_train, Ycal_train, A_max, fold);
            A_opt = CV.optPC;
            PLS = pls(Xcal_train, Ycal_train, A_opt, 'center');
            coef = PLS.coef_origin;
            coef = coef(1:end-1, end);
            vector(j, :) = coef';
        end

        % 曼哈顿距离 + 单链 相邻聚类
        [clusters, cluster_idx] = adjacent_agglomerative( ...
            vector, 'metric','cityblock', 'link','min', 'k', num_clusters,'standardize', false);

        
        % hyper priors for alpha & beta
        a=1e-3; b=1e-3;
        c=1e-2; d=1e-2;


        % initial values
        alpha = ones(num_clusters,1);  % initial values
        gamma = ones(num_clusters,1);
        beta = 1/mean(pre_Ytrain.^2);

        kern = pre_Xtrain'*pre_Xtrain;
        %kern2 = X*X';
        Xt = pre_Xtrain'*pre_Ytrain;

        % extract index
        id = cell(1,num_clusters);
        for j = 1 : num_clusters;
	        id{j} = find(cluster_idx==j);
        end

        % evidence maximization
        iter = 50; L_old = -1e10;
        for i = 1 : iter;
            A = compA(alpha, num_clusters, cluster_idx, id);  
            clear Ui mn;

            Hessian	= kern*beta + diag(A);
            U		= chol(Hessian);
            Ui		= inv(U);
            mn  	= (Ui * (Ui' * Xt)) * beta;

            clear Hessian U;
            ED		= sum((pre_Ytrain-pre_Xtrain*mn).^2); % Data error
            betaED	= beta*ED;
            logBeta	= M*log(beta); 
            logdetH	= -2*sum(log(diag(Ui)));
            diagSig	= sum(Ui.^2,2);


	        % calculate type II log-likelihood

	        L = -0.5 * ( logdetH - logBeta - sum(log(A)) + betaED + (mn.^2)'*A ... % likelihood
                +a*sum(log(alpha)) - b*sum(alpha) + c*log(beta) - d*beta ); % prior
	        fprintf('Iter %d: LogLH=%f, beta=%f\n', i, L, beta);
	        if L-L_old < 1e-2
		        break;
	        end
	        L_old = L;

            % update alpha/beta/gamma
            for j = 1 : num_clusters
		    gamma(j) = length(id{j}) - alpha(j)*sum( diagSig(id{j}) );
		    mu2_j = sum(mn(id{j}).^2); 
		    alpha(j) = (2*a+gamma(j)) / (2*b+mu2_j);
            end
	        beta = ( M - sum(gamma) + 2*c ) / ( ED + 2*d );
        end
        A_VIBR.w = mn;
        A_VIBR.L = L;
end

    
function [clusters, idx, S] = adjacent_agglomerative(V, varargin)

p = inputParser;
addParameter(p,'k',[], @(x)isnumeric(x) && isscalar(x) && x>=1);
% 兼容占位：若用户传了这些参数，校验必须等于固定值
addParameter(p,'metric','cityblock');     % 固定
addParameter(p,'link','min');             % 固定
addParameter(p,'standardize',false);      % 固定
parse(p,varargin{:});

k_target = p.Results.k;
if isempty(k_target)
    error('adjacent_agglomerative: 请通过 name-value 传入目标簇数参数 ''k''。');
end
% 校验固定设定是否被误传为其他值
if ~strcmpi(p.Results.metric,'cityblock')
    error('本函数已固定 metric="cityblock"。请勿传入其它取值。');
end
if ~strcmpi(p.Results.link,'min')
    error('本函数已固定 link="min"（最小链接/单链）。请勿传入其它取值。');
end
if ~(islogical(p.Results.standardize) && ~p.Results.standardize)
    error('本函数已固定 standardize=false（不做标准化）。请勿传入 true。');
end

% ------- 距离/相似度矩阵：固定为 cityblock（曼哈顿） -------
[~, P] = size(V);
D = squareform(pdist(V','cityblock'));  % 对列（变量）之间计算曼哈顿距离
S = -D;                                 % 转成“相似度”（数值越大越相似）
S(eye(P)==1) = 0;                       % 对角不参与跨簇比较，设 0 即可

% ------- 相邻约束聚类：固定为最小链接（single-link） -------
% 初始化为 P 个相邻单元素簇
C = arrayfun(@(i) i, 1:P, 'UniformOutput', false);

% 迭代合并相邻簇，直到 k_target
while numel(C) > k_target
    bestScore = -Inf;
    bestIdx   = -1;

    for i = 1:numel(C)-1
        I = C{i}; J = C{i+1};
        block = S(I, J);
        score = min(block(:));  % 固定：min 链接

        if score > bestScore
            bestScore = score;
            bestIdx = i;
        end
    end

    % 合并最佳相邻对
    C{bestIdx} = [C{bestIdx}, C{bestIdx+1}];
    C(bestIdx+1) = [];
end

% ------- 输出 -------
clusters = C;
idx = zeros(P,1);
for t = 1:numel(C)
    idx(C{t}) = t;
end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%        organize alpha into a diagonal matrix A
function A = compA(alpha, nblocks, block_index, id)
M = length(block_index);
A = zeros(M,1);

for j = 1 : nblocks;
	A(id{j}) = alpha(j);
end
end