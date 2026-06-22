clear; 
clc;

%% Carpeta de salida
% Aquí dejo todos los archivos que genera el script: figuras, vídeo y modelo
% Si la carpeta ya existe, MATLAB simplemente sigue adelante

carpeta_salida = 'Resultados_PINN_Nuclear';

if ~exist(carpeta_salida, 'dir')
    mkdir(carpeta_salida);
end


%% Parámetros físicos del problema
% Estos son los valores con los que se construye el caso simulado
% La velocidad real se usa para generar los datos y luego comprobar si la PINN
% consigue recuperarla, pero no se le da directamente a la red

D_real = 700; % coeficiente de difusión (m^2/s)
V_real = 0.1; % velocidad real usada como referencia final (m/s)
L = 10000; % longitud del dominio espacial (m)
Tmax = 24*3600; % tiempo total de simulación: 24 horas en segundos
beta0 = 500000; % valor inicial de la condición de contorno izquierda

% Decaimiento radiactivo del Iodo-131, usando una vida media de 8 días
lambda = log(2) / (8 * 24 * 3600);

% Parámetros auxiliares que aparecen al escribir la solución analítica
a = V_real / (2 * D_real);
alpha = V_real^2 / (4 * D_real) + lambda;

% Pesos de los tres modos que forman parte de la solución analítica
A = [-2200000, -50000, -20000];

%% Autovalores de la solución analítica
% Calculamos los primeros tres valores de mu resolviendo:
% tan(mu*L) - (2*D*mu)/V = 0

mu = zeros(3,1);

gamma = 2*D_real/(V_real*L);
f_y = @(y) tan(y) - gamma*y;

contador = 1;

% Cuando gamma es mayor que 1 aparece una primera raíz en este intervalo
if gamma > 1
    y_raiz = fzero(f_y, [1e-9, pi/2 - 1e-9]);
    mu(contador) = y_raiz / L;
    contador = contador + 1;
end

% Las siguientes raíces positivas se buscan por intervalos
k = 1;
while contador <= 3
    izquierda = k*pi + 1e-9;
    derecha = k*pi + pi/2 - 1e-9;

    y_raiz = fzero(f_y, [izquierda, derecha]);
    mu(contador) = y_raiz / L;

    contador = contador + 1;
    k = k + 1;
end

%% Solución analítica para crear los datos
% Esta expresión solo se usa para fabricar los datos de sensores y para
% comparar al final. Durante el entrenamiento, la red no tiene acceso a esta
% solución completa

C_exacta = @(x, t) exp(a * x - alpha * t) .* ( A(1) * exp(-D_real * mu(1)^2 * t) .* sin(mu(1) * x) + A(2) * exp(-D_real * mu(2)^2 * t) .* sin(mu(2) * x) + ...
        A(3) * exp(-D_real * mu(3)^2 * t) .* sin(mu(3) * x) + beta0 * (1 + V_real * x ./ (2 * D_real - V_real * L)));

%% Datos de sensores
% Colocamos sensores en varios puntos del dominio y simulamos sus medidas
% cada dos horas

x_sens = [500, 1000, 1500, 2000, 2500, 3000, 3500, 5000, 7500, 10000]';
t_sens = (7200:7200:Tmax)';

[X_sens, T_sens] = meshgrid(x_sens, t_sens);

% Lecturas sin ruido
C_sens_limpia = C_exacta(X_sens(:)', T_sens(:)');

% Añadimos ruido moderado para que las medidas se parezcan más a datos reales
ruido_general = 0.03;
rng(42); % Fijamos la semilla para poder repetir exactamente el mismo experimento
C_sens = C_sens_limpia .* (1 + ruido_general * randn(size(C_sens_limpia)));

% Vamos a forzar un sensor claramente peor: el situado en x = 5000 m
x_sensor_malo = 5000;

% A este sensor le damos bastante más ruido que al resto
ruido_sensor_malo = 0.15;

% Localizamos todas las lecturas de ese sensor
mascara_sensor_malo = abs(X_sens(:)' - x_sensor_malo) < 1e-12;

% Reemplazamos esas lecturas por una versión más ruidosa
C_sens(mascara_sensor_malo) = C_sens_limpia(mascara_sensor_malo) .* (1 + ruido_sensor_malo * randn(1, sum(mascara_sensor_malo)));

% Evitamos concentraciones negativas
C_sens(C_sens < 0) = 0;

%% Condición inicial y condición de contorno
% Construimos la condición inicial C0(x) y la condición de contorno izquierda
% La condición inicial sale de evaluar la forma analítica en t = 0

N_start = 500;
x_start_fis = linspace(0, L, N_start);
t_start_fis = zeros(1, N_start);

% Perfil inicial de la concentración
w0_start_fis = A(1) * sin(mu(1) * x_start_fis) + A(2) * sin(mu(2) * x_start_fis) + A(3) * sin(mu(3) * x_start_fis);
K_start_fis = beta0 * (1 + V_real * x_start_fis ./ (2 * D_real - V_real * L));
C_start_fis = exp(a * x_start_fis) .* (w0_start_fis + K_start_fis);

% Contorno izquierdo: C(0,t)=beta(t)
N_bd = 200;
x_bd_fis = zeros(1, N_bd);
t_bd_fis = linspace(0, Tmax, N_bd);

C_bd_fis = beta0 * exp(-alpha * t_bd_fis);

%% Escalado de la concentración
% Trabajamos con la concentración normalizada para que el entrenamiento sea
% más estable. La red aprende c = C/C_scale

C_scale = max(abs([C_sens(:); C_sens_limpia(:); C_start_fis(:); C_bd_fis(:)]));
if C_scale == 0
    C_scale = 1;
end

%% Normalización del dominio y preparación de los datos
% Desde este punto, las coordenadas espaciales y temporales se pasan a la red
% normalizadas entre 0 y 1

% Datos observados por los sensores
X_obs = dlarray(X_sens(:)' / L, 'CB');
T_obs = dlarray(T_sens(:)' / Tmax, 'CB');
C_obs_target = dlarray(C_sens / C_scale, 'CB');

% Datos de la condición inicial
X_start = dlarray(x_start_fis / L, 'CB');
T_start = dlarray(t_start_fis / Tmax, 'CB');
C_start_target = dlarray(C_start_fis / C_scale, 'CB');

% Datos del contorno izquierdo
X_bd = dlarray(x_bd_fis / L, 'CB');
T_bd = dlarray(t_bd_fis / Tmax, 'CB');
C_bd_target = dlarray(C_bd_fis / C_scale, 'CB');

% Puntos del contorno derecho, donde se impondrá la condición Robin
X_bdR = dlarray(ones(1, N_bd), 'CB');
T_bdR = dlarray(t_bd_fis / Tmax, 'CB');


%% Red neuronal e hiperparámetros básicos
% La red recibe dos entradas, posición y tiempo y devuelve la concentración
% normalizada. 
% Su usa tanh como funcion de activacion

fcBlock = [
    fullyConnectedLayer(30)
    tanhLayer];

layers = [
    featureInputLayer(2)
    repmat(fcBlock, [6 1])
    fullyConnectedLayer(1)];

net = dlnetwork(layers);

%% Parámetro físico que queremos identificar
% Entrenamos log(V) en lugar de V directamente. Así, al recuperar V = exp(log_V),
% nos aseguramos de que la velocidad identificada sea positiva

V_inicial = 0.3;
log_V = dlarray(log(V_inicial));

%% Puntos interiores para imponer la EDP
% Para pedirle a la
% red que respete la ecuación diferencial dentro del dominio

N_int = 5000;
rng(1);
X_int = dlarray(rand(1, N_int), 'CB');
T_int = dlarray(rand(1, N_int), 'CB');

%% Configuración del entrenamiento
% Adam actualiza tanto los pesos de la red como el parámetro log_V
% Uso varios tramos de learning rate para empezar rápido y después refinar

numIts = 12000;

learningRate = 3e-3;
learningRate_V = 5e-3;

learningRate_media = 8e-4;
learningRate_V_media = 2e-3;

learningRate_baja = 4.5e-4;
learningRate_V_baja = 7.5e-4;

learningRate_refinar = 2e-4;
learningRate_V_refinar = 2e-4;

averageGrad = [];
averageSqGrad = [];
averageGrad_V = [];
averageSqGrad_V = [];

% Guardamos las pérdidas y la evolución de V para analizarlas al terminar
history.loss = zeros(numIts, 1);
history.loss_pde = zeros(numIts, 1);
history.loss_obs = zeros(numIts, 1);
history.loss_ic = zeros(numIts, 1);
history.loss_bc = zeros(numIts, 1);
history.V = zeros(numIts, 1);

%% Figura del entrenamiento

fig = figure('Name', 'Entrenamiento de la red y obtención de V', 'Position', [50 50 1100 550], 'WindowStyle', 'normal');

ax1 = subplot(1, 2, 1);
hold(ax1, 'on'); grid(ax1, 'on'); set(ax1, 'YScale', 'log');
xlabel(ax1, 'Iteracion'); ylabel(ax1, 'MSE');
title(ax1, 'Pérdidas');
h_total = animatedline(ax1, 'Color', 'k', 'LineWidth', 1.5, 'DisplayName', 'Total');
h_edp = animatedline(ax1, 'Color', 'b', 'LineWidth', 1.2, 'DisplayName', 'EDP');
h_obs = animatedline(ax1, 'Color', 'r', 'LineWidth', 1.2, 'DisplayName', 'Datos sensores');
h_ic = animatedline(ax1, 'Color', [0.2 0.6 0.2], 'LineWidth', 1.2, 'DisplayName', 'Condicion inicial');
h_bc = animatedline(ax1, 'Color', [0.7 0.2 0.7], 'LineWidth', 1.2, 'DisplayName', 'Contorno');
legend(ax1, 'Location', 'northeast');


ax2 = subplot(1, 2, 2);
hold(ax2, 'on'); grid(ax2, 'on');
yline(ax2, V_real, 'k--', 'LineWidth', 1.5, 'DisplayName', sprintf('V real = %.3f m/s', V_real));
xlabel(ax2, 'Iteracion'); ylabel(ax2, 'V identificado (m/s)');
title(ax2, 'Identificacion de V');
h_V = animatedline(ax2, 'Color', 'r', 'LineWidth', 2, 'DisplayName', 'PINN');
legend(ax2, 'Location', 'northeast');

%% Bucle de entrenamiento

fprintf('\nIniciando entrenamiento...\n');
fprintf('%6s | %10s | %10s | %10s | %10s | %10s | %8s\n', ...
    'Iteracion', 'Loss total', 'Loss EDP', 'Loss Obs (Sensores)', 'Loss condicion inicial', 'Loss BC (contorno)',  'V');
fprintf('%s\n', repmat('-', 1, 120));

for it = 1:numIts
    [loss, gradients, grad_logV, loss_edp, loss_obs, loss_start, loss_bd] = ...
    dlfeval(@computeLoss, net, log_V, D_real, lambda, L, Tmax, ...
            X_int, T_int, ...
            X_start, T_start, C_start_target, ...
            X_bd, T_bd, C_bd_target, ...
            X_bdR, T_bdR, ...
            X_obs, T_obs, C_obs_target);

    % Bajamos el learning rate por fases. Al principio interesa avanzar rápido
    % al final conviene hacer pasos más pequeños para no oscilar
    if it <= 4000
        lr_red_actual = learningRate;
        lr_V_actual   = learningRate_V;
    elseif (it > 4000 && it <= 7500)
        lr_red_actual = learningRate_media;
        lr_V_actual   = learningRate_V_media;
    elseif (it > 7500 && it <= 10000)
        lr_red_actual = learningRate_baja;
        lr_V_actual   = learningRate_V_baja;
    else
        lr_red_actual = learningRate_refinar;
        lr_V_actual   = learningRate_V_refinar;
    end

    [net, averageGrad, averageSqGrad] = adamupdate(net, gradients, averageGrad, averageSqGrad, it, lr_red_actual);
    [log_V, averageGrad_V, averageSqGrad_V] = adamupdate(log_V, grad_logV, averageGrad_V, averageSqGrad_V, it, lr_V_actual);
    V_actual = exp(extractdata(log_V));

    % Guardamos el estado de esta iteración
    history.loss(it) = extractdata(loss);
    history.loss_pde(it) = extractdata(loss_edp);
    history.loss_obs(it) = extractdata(loss_obs);
    history.loss_ic(it) = extractdata(loss_start);
    history.loss_bc(it) = extractdata(loss_bd);
    history.V(it) = V_actual;

    % Actualizamos las curvas de entrenamiento
    addpoints(h_total, it, extractdata(loss));
    addpoints(h_edp, it, extractdata(loss_edp));
    addpoints(h_obs, it, extractdata(loss_obs));
    addpoints(h_ic, it, extractdata(loss_start));
    addpoints(h_bc, it, extractdata(loss_bd));
    addpoints(h_V, it, V_actual);

    % Imprimimos cada 20 iteraciones
    if mod(it, 20) == 0
        drawnow limitrate;

        fprintf('%9d | %10.4e | %10.4e | %19.4e | %22.4e | %18.4e | %8.4f\n', it, extractdata(loss), extractdata(loss_edp), extractdata(loss_obs), ...
            extractdata(loss_start), extractdata(loss_bd), V_actual);
    end
end

% Guardamos la figura del entrenamiento en imagen y en formato .fig
nombre_imagen_entrenamiento = fullfile(carpeta_salida, 'figura_entrenamiento_PINN_V.png');
exportgraphics(fig, nombre_imagen_entrenamiento, 'Resolution', 300);

nombre_fig_entrenamiento = fullfile(carpeta_salida, 'figura_entrenamiento_PINN_V.fig');
savefig(fig, nombre_fig_entrenamiento);

fprintf('Figura final del entrenamiento guardada en:\n%s\n', nombre_imagen_entrenamiento);

%% Vídeo del entrenamiento
% Con el historial ya guardado, reconstruimos la evolución de las curvas y
% la exportamos como un vídeo

nombre_video = fullfile(carpeta_salida, 'entrenamiento_PINN.mp4');

video_aprendizaje = VideoWriter(nombre_video, 'MPEG-4');
video_aprendizaje.FrameRate = 12;
video_aprendizaje.Quality = 90;
open(video_aprendizaje);

cadaCuantasIteracionesVideo = 20;

iteraciones_video = 1:cadaCuantasIteracionesVideo:numIts;

if iteraciones_video(end) ~= numIts
    iteraciones_video = [iteraciones_video, numIts];
end

figVideo = figure('Visible', 'off', 'Position', [100 100 1000 500]);

axv1 = subplot(1, 2, 1, 'Parent', figVideo);
hold(axv1, 'on');
grid(axv1, 'on');
set(axv1, 'YScale', 'log');
xlabel(axv1, 'Iteracion');
ylabel(axv1, 'MSE');
title(axv1, 'Pérdidas');

line_total = plot(axv1, NaN, NaN, 'k', 'LineWidth', 1.5);
line_edp = plot(axv1, NaN, NaN, 'b', 'LineWidth', 1.2);
line_obs = plot(axv1, NaN, NaN, 'r', 'LineWidth', 1.2);
line_ic = plot(axv1, NaN, NaN, 'Color', [0.2 0.6 0.2], 'LineWidth', 1.2);
line_bc = plot(axv1, NaN, NaN, 'Color', [0.7 0.2 0.7], 'LineWidth', 1.2);

legend(axv1, {'Total', 'EDP', 'Datos sensores', 'Condicion inicial', 'Contorno'}, 'Location', 'northeast');

% Segunda gráfica del vídeo: evolución de la velocidad estimada
axv2 = subplot(1, 2, 2, 'Parent', figVideo);
hold(axv2, 'on');
grid(axv2, 'on');
xlabel(axv2, 'Iteracion');
ylabel(axv2, 'V identificado (m/s)');
title(axv2, 'Identificacion de V');

line_V_real = yline(axv2, V_real, 'k--', 'LineWidth', 1.5);
line_V = plot(axv2, NaN, NaN, 'r', 'LineWidth', 2);

legend(axv2, {'V real', 'PINN'}, 'Location', 'northeast');

% Ajustamos el eje vertical de pérdidas usando los valores reales guardados
todas_perdidas = [history.loss(:); history.loss_pde(:); history.loss_obs(:); history.loss_ic(:); history.loss_bc(:)];

todas_perdidas = todas_perdidas(isfinite(todas_perdidas) & todas_perdidas > 0);

if isempty(todas_perdidas)
    ylim_perdidas = [1e-8, 1];
else
    ylim_perdidas = [10^floor(log10(min(todas_perdidas))), 10^ceil(log10(max(todas_perdidas)))];
end

ylim(axv1, ylim_perdidas);
xlim(axv1, [1 numIts]);

ylim(axv2, [0, max([history.V(:); V_real]) * 1.10]);
xlim(axv2, [1 numIts]);

nombre_frame_temporal = fullfile(carpeta_salida, 'frame_temporal_video.png');

fprintf("\nGenerando video del entrenamiento...")

for k = iteraciones_video
    set(line_total, 'XData', 1:k, 'YData', history.loss(1:k));
    set(line_edp, 'XData', 1:k, 'YData', history.loss_pde(1:k));
    set(line_obs, 'XData', 1:k, 'YData', history.loss_obs(1:k));
    set(line_ic, 'XData', 1:k, 'YData', history.loss_ic(1:k));
    set(line_bc, 'XData', 1:k, 'YData', history.loss_bc(1:k));
    set(line_V, 'XData', 1:k, 'YData', history.V(1:k));

    sgtitle(figVideo, sprintf('Entrenamiento PINN - iteracion %d de %d', k, numIts));
    
    drawnow;                          
    frame = getframe(figVideo);       
    writeVideo(video_aprendizaje, frame);
end

close(video_aprendizaje);
close(figVideo);

if exist(nombre_frame_temporal, 'file')
    delete(nombre_frame_temporal);
end

fprintf('\nVideo del entrenamiento guardado en:\n%s\n', nombre_video);

%% Resultado numérico de la identificación
% Recuperamos la velocidad final a partir del parámetro entrenado log_V

V_identificado = exp(extractdata(log_V));

fprintf('\n============================================================\n');
fprintf('RESULTADO FINAL: IDENTIFICACION DE V\n');
fprintf('V real: %.6f m/s\n', V_real);
fprintf('V identificado: %.6f m/s\n', V_identificado);
fprintf('Error relativo V: %.2f %%\n', 100 * abs(V_identificado - V_real) / V_real);
fprintf('============================================================\n');

%% Resumen final de pérdidas

loss_final = history.loss(end);
loss_edp_final = history.loss_pde(end);
loss_obs_final = history.loss_obs(end);
loss_ic_final = history.loss_ic(end);
loss_bc_final = history.loss_bc(end);

w_edp_resumen = 7.0;
w_obs_resumen = 3.0;
w_start_resumen = 15.0;
w_bd_resumen = 6.0;

aporte_edp = w_edp_resumen * loss_edp_final;
aporte_obs = w_obs_resumen * loss_obs_final;
aporte_ic = w_start_resumen * loss_ic_final;
aporte_bc = w_bd_resumen * loss_bc_final;

loss_total_reconstruida = aporte_edp + aporte_obs + aporte_ic + aporte_bc;

porc_edp = 100 * aporte_edp / loss_total_reconstruida;
porc_obs = 100 * aporte_obs / loss_total_reconstruida;
porc_ic = 100 * aporte_ic / loss_total_reconstruida;
porc_bc = 100 * aporte_bc / loss_total_reconstruida;

rmse_obs_pct = 100 * sqrt(loss_obs_final);
rmse_ic_pct = 100 * sqrt(loss_ic_final);
rmse_bc_pct = 100 * sqrt(loss_bc_final);

fprintf('\n============================================================\n');
fprintf('RESUMEN FINAL DE PERDIDAS\n');
fprintf('Loss total final: %.6e\n', loss_final);
fprintf('Loss total reconstruida: %.6e\n', loss_total_reconstruida);
fprintf('\n');

fprintf('Perdidas finales individuales:\n');
fprintf('EDP: %.6e\n', loss_edp_final);
fprintf('Sensores: %.6e\n', loss_obs_final);
fprintf('Condicion inicial: %.6e\n', loss_ic_final);
fprintf('Contorno: %.6e\n', loss_bc_final);
fprintf('\n');

%% Comparación con la solución analítica
% Evaluamos la red en una malla y la comparamos con la solución exacta
% Como la red devuelve concentración normalizada, deshacemos el escalado con
% C_scale antes de graficar

x_plot = linspace(0, L, 200);
t_plot = linspace(0, Tmax, 100);
[X_plot, T_plot] = meshgrid(x_plot, t_plot);

X_flat = dlarray(X_plot(:)' / L, 'CB');
T_flat = dlarray(T_plot(:)' / Tmax, 'CB');

C_pred_flat = forward(net, cat(1, X_flat, T_flat));
C_pred = C_scale * reshape(extractdata(C_pred_flat), size(X_plot));

C_real_plot = C_exacta(X_plot, T_plot);

% Error relativo en porcentaje, punto a punto
error_relativo = 100 * abs(C_real_plot - C_pred) ./ max(abs(C_real_plot), eps);

figComparacion = figure('Name', 'Comparativa PINN vs solucion analitica', 'Position', [50 550 1400 420]);

% Concentración calculada por la PINN
subplot(1, 3, 1);
surf(x_plot / 1000, t_plot / 3600, C_pred, 'EdgeColor', 'none');
shading interp; colormap(jet); colorbar;
xlabel('x (km)');
ylabel('t (horas)');
zlabel('C_{PINN} (Bq/m^3)');
title(sprintf('Concentración aproximada por la PINN: V=%.3f', V_identificado));
view(135, 30);

% Concentración exacta usada como referencia
subplot(1, 3, 2);
surf(x_plot / 1000, t_plot / 3600, C_real_plot, 'EdgeColor', 'none');
shading interp; colormap(jet); colorbar;
xlabel('x (km)');
ylabel('t (horas)');
zlabel('C (Bq/m^3)');
title(sprintf('Concentración analítica: V=%.3f', V_real));
view(135, 30);

% Diferencia relativa entre ambas soluciones
subplot(1, 3, 3);
surf(x_plot / 1000, t_plot / 3600, error_relativo, 'EdgeColor', 'none');
shading interp; colormap(hot); colorbar;
xlabel('x (km)');
ylabel('t (horas)');
zlabel('Error relativo (%)');
title('Error relativo entre PINN y solución analítica');
view(135, 30);

%% Guardar figura de comparación
% Exportamos la comparativa en PNG y también en formato editable de MATLAB

nombre_imagen_comparacion = fullfile(carpeta_salida, 'comparativa_PINN_vs_analitica.png');
exportgraphics(figComparacion, nombre_imagen_comparacion, 'Resolution', 300);

nombre_fig_comparacion = fullfile(carpeta_salida, 'comparativa_PINN_vs_analitica.fig');
savefig(figComparacion, nombre_fig_comparacion);

fprintf('Figura de comparacion guardada en:\n%s\n', nombre_imagen_comparacion);

%% Guardar el modelo
% Dejamos guardados la red, el parámetro identificado y los valores necesarios
% para reutilizar el modelo sin tener que entrenarlo otra vez

save('Parametros_PINN_Nuclear.mat', ...
    'net', 'log_V', 'C_scale', 'L', 'Tmax', 'history', ...
    'D_real', 'V_real', 'beta0', 'lambda', 'A', 'mu', 'a', 'alpha');

fprintf('\nRed y parametros guardados en Parametros_PINN_Nuclear.mat\n');

%% Función de pérdida
function [loss, gradients, grad_logV, loss_edp, loss_obs, loss_start, loss_bd] = ...
    computeLoss(net, log_V, D_real, lambda, L, Tmax, ...
                X_int, T_int, ...
                X_start, T_start, C_start_target, ...
                X_bd, T_bd, C_bd_target, ...
                X_bdR, T_bdR, ...
                X_obs, T_obs, C_obs_target)

    % Pasamos de log_V a V. Así mantenemos V positiva durante todo el entrenamiento
    V = exp(log_V);

    % Coeficientes de la EDP después de normalizar x y t
    D_adim = D_real * Tmax / L^2;
    V_adim = V * Tmax / L;
    lambda_adim = lambda * Tmax;

    %% Pérdida de la EDP en el interior del dominio

    C_int = forward(net, cat(1, X_int, T_int));

    % Derivadas primeras respecto a posición y tiempo
    grad_C_int = dlgradient(sum(C_int, 'all'), {X_int, T_int}, EnableHigherDerivatives=true);
    dCdX = grad_C_int{1};
    dCdT = grad_C_int{2};

    % Segunda derivada espacial
    dCdXX = dlgradient(sum(dCdX, 'all'), X_int, EnableHigherDerivatives=true);

    % Residuo de la ecuación advección-difusión-decaimiento en variables normalizadas
    residuo = dCdT - D_adim*dCdXX + V_adim*dCdX + lambda_adim*C_int;
    loss_edp = mean(residuo.^2, 'all');

    %% Pérdida asociada a los sensores

    C_obs_pred = forward(net, cat(1, X_obs, T_obs));
    loss_obs = mean((C_obs_pred - C_obs_target).^2, 'all');

    %% Pérdida de la condición inicial

    C_start_pred = forward(net, cat(1, X_start, T_start));
    loss_start = mean((C_start_pred - C_start_target).^2, 'all');

    %% Pérdida de las condiciones de contorno

    % Contorno izquierdo
    C_bd_izq_pred = forward(net, cat(1, X_bd, T_bd));
    loss_bd_izq = mean((C_bd_izq_pred - C_bd_target).^2, 'all');
    
    % Contorno derecho
    C_bd_der_pred = forward(net, cat(1, X_bdR, T_bdR));
    
    dCdX_bd_der = dlgradient(sum(C_bd_der_pred, 'all'), X_bdR, EnableHigherDerivatives=true);
    residuo_robin = -D_adim*dCdX_bd_der + V_adim*C_bd_der_pred;
    loss_bd_der = mean(residuo_robin.^2, 'all');
    
    % Sumamos ambos contornos en una sola pérdida
    loss_bd = loss_bd_izq + loss_bd_der;

    %% Pérdida total

    w_edp = 7.0;
    w_obs = 3.0;
    w_start = 15.0;
    w_bd = 6.0;

    loss = w_edp*loss_edp + w_obs*loss_obs + w_start*loss_start + w_bd*loss_bd;

    % Gradientes para actualizar la red y también el parámetro log_V
    [gradients, grad_logV] = dlgradient(loss, net.Learnables, log_V);
end