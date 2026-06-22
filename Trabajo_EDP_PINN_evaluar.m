clearvars -except ans;
clc;

%% Cargar modelo entrenado

archivo_modelo = 'Parametros_PINN_Nuclear.mat';
if isfile(archivo_modelo)
    load(archivo_modelo);
    fprintf('Modelo cargado correctamente desde %s\n', archivo_modelo);
else
    error('No se ha encontrado el archivo %s', archivo_modelo);
end

carpeta_resultados = 'Resultados_PINN_Nuclear';

if ~exist(carpeta_resultados, 'dir')
    mkdir(carpeta_resultados);
end

%% Coeficientes de la solución analítica

coef_a = V_real / (2 * D_real);
coef_b = -V_real^2 / (4 * D_real) - lambda;
V_pinn = exp(extractdata(log_V));

%% Solución analítica

C_analitica = @(x,t) exp(coef_a .* x + coef_b .* t) .* ( ...
    A(1) .* exp(-D_real .* mu(1).^2 .* t) .* sin(mu(1) .* x) + ...
    A(2) .* exp(-D_real .* mu(2).^2 .* t) .* sin(mu(2) .* x) + ...
    A(3) .* exp(-D_real .* mu(3).^2 .* t) .* sin(mu(3) .* x) + ...
    beta0 .* (1 + V_real .* x ./ (2 .* D_real - V_real .* L)) );

%% Malla de evaluación

x_malla = linspace(0, L, 250);
t_malla = linspace(0, Tmax, 250);
[X_malla, T_malla] = meshgrid(x_malla, t_malla);
X_malla_normalizada = dlarray(X_malla(:)' ./ L, 'CB');
T_malla_normalizada = dlarray(T_malla(:)' ./ Tmax, 'CB');

C_pinn_normalizada = forward(net, cat(1, X_malla_normalizada, T_malla_normalizada));
C_pinn_malla = C_scale .* reshape(extractdata(C_pinn_normalizada), size(X_malla));
C_analitica_malla = C_analitica(X_malla, T_malla);

%% Error relativo en la malla

umbral_concentracion = 1e-12 * C_scale;
error_absoluto = abs(C_analitica_malla - C_pinn_malla);
error_relativo = 100 .* error_absoluto ./ max(abs(C_analitica_malla), umbral_concentracion);

% Error relativo máximo en toda la malla
[error_relativo_maximo_malla, indice_error_maximo] = max(error_relativo(:));
[fila_error_maximo, columna_error_maximo] = ind2sub(size(error_relativo), indice_error_maximo);
x_error_maximo = x_malla(columna_error_maximo);
t_error_maximo = t_malla(fila_error_maximo);

% Error relativo máximo en la montaña (en x = L = 10 km)
indice_montana = length(x_malla);
error_relativo_montana = error_relativo(:, indice_montana);
[error_relativo_maximo_montana, fila_error_montana] = max(error_relativo_montana);

t_error_montana = t_malla(fila_error_montana);

%% Resultados por pantalla

fprintf('\n============================================================\n');
fprintf('EVALUACION FINAL DE LA PINN\n');
fprintf('============================================================\n');
fprintf('V real: %.6f m/s\n', V_real);
fprintf('V identificado: %.6f m/s\n', V_pinn);
fprintf('Error relativo en V: %.4f %%\n', 100 * abs(V_pinn - V_real) / V_real);
fprintf('\n');

fprintf('Error relativo maximo en toda la malla: %.4f %%\n', error_relativo_maximo_malla);
fprintf('Se alcanza en x = %.2f m, t = %.2f h\n', x_error_maximo, t_error_maximo / 3600);
fprintf('\n');

fprintf('Error relativo máximo en la montaña, x = 10 km: %.4f %%\n', error_relativo_maximo_montana);
fprintf('Se alcanza en t = %.2f h\n', t_error_montana / 3600);
fprintf('============================================================\n');

%% Figura comparativa PINN y analitica

figura_evaluacion = figure('Name', 'Evaluacion PINN', 'Position', [100, 100, 1350, 420]);
subplot(1, 3, 1);
surf(X_malla ./ 1000, T_malla ./ 3600, C_pinn_malla, 'EdgeColor', 'none');
view(0, 90);
colorbar;
axis tight;
title(sprintf('PINN, V=%.4f m/s', V_pinn));
xlabel('x (km)');
ylabel('t (h)');

subplot(1, 3, 2);
surf(X_malla ./ 1000, T_malla ./ 3600, C_analitica_malla, 'EdgeColor', 'none');
view(0, 90);
colorbar;
axis tight;
title('Solución analítica');
xlabel('x (km)');
ylabel('t (h)');

subplot(1, 3, 3);
surf(X_malla ./ 1000, T_malla ./ 3600, error_relativo, 'EdgeColor', 'none');
view(0, 90);
colorbar;
axis tight;
title('Error relativo (%)');
xlabel('x (km)');
ylabel('t (h)');

nombre_figura_evaluacion = fullfile(carpeta_resultados, 'evaluacion_PINN.png');
exportgraphics(figura_evaluacion, nombre_figura_evaluacion, 'Resolution', 300);
savefig(figura_evaluacion, fullfile(carpeta_resultados, 'evaluacion_PINN.fig'));
fprintf('\nFigura general guardada en:\n%s\n', nombre_figura_evaluacion);

%% Figura de la condición inicial

C0_analitica = C_analitica_malla(1, :);
C0_pinn = C_pinn_malla(1, :);

figura_condicion_inicial = figure('Name', 'Condicion inicial', 'Position', [150, 150, 850, 450]);
plot(x_malla ./ 1000, C0_analitica, 'k-', 'LineWidth', 2);
hold on;
plot(x_malla ./ 1000, C0_pinn, 'r--', 'LineWidth', 2);
grid on;
xlabel('x (km)');
ylabel('C(x,0) (Bq/m^3)');
title('Condición inicial: PINN vs solución analítica');
legend('Analítica', 'PINN', 'Location', 'best');

nombre_figura_condicion_inicial = fullfile(carpeta_resultados, 'condicion_inicial_PINN.png');
exportgraphics(figura_condicion_inicial, nombre_figura_condicion_inicial, 'Resolution', 300);
savefig(figura_condicion_inicial, fullfile(carpeta_resultados, 'condicion_inicial_PINN.fig'));
fprintf('Figura de condición inicial guardada en:\n%s\n', nombre_figura_condicion_inicial);

%% Figura en la montaña x = 10 km

C_montana_analitica = C_analitica_malla(:, indice_montana);
C_montana_pinn = C_pinn_malla(:, indice_montana);

figura_montana = figure('Name', 'Evolucion en la montaña', 'Position', [200, 200, 900, 650]);
subplot(2, 1, 1);
plot(t_malla ./ 3600, C_montana_analitica, 'k-', 'LineWidth', 2);
hold on;
plot(t_malla ./ 3600, C_montana_pinn, 'r--', 'LineWidth', 2);
grid on;
xlabel('t (h)');
ylabel('C(10 km,t) (Bq/m^3)');
title('Concentración en la barrera orográfica: PINN vs solución analítica');
legend('Analítica', 'PINN', 'Location', 'best');

subplot(2, 1, 2);
plot(t_malla ./ 3600, error_relativo_montana, 'b-', 'LineWidth', 2);
grid on;

xlabel('t (h)');
ylabel('Error relativo (%)');
title('Error relativo en la barrera orográfica');

nombre_figura_montana = fullfile(carpeta_resultados, 'evolucion_montana_PINN.png');
exportgraphics(figura_montana, nombre_figura_montana, 'Resolution', 300);
savefig(figura_montana, fullfile(carpeta_resultados, 'evolucion_montana_PINN.fig'));

fprintf('Figura de evolución en la montaña guardada en:\n%s\n', nombre_figura_montana);

%% Vídeo de evaluación temporal

nombre_video_evaluacion = fullfile(carpeta_resultados, 'video_evaluacion_PINN.mp4');

limite_inferior_C = min([C_analitica_malla(:); C_pinn_malla(:)]);
limite_superior_C = max([C_analitica_malla(:); C_pinn_malla(:)]);

figura_video = figure('Visible', 'off', 'Position', [100, 100, 1000, 520]);
ejes_video = axes('Parent', figura_video);
hold(ejes_video, 'on');
grid(ejes_video, 'on');

curva_analitica = plot(ejes_video, x_malla ./ 1000, C_analitica_malla(1, :), 'k-', 'LineWidth', 2, 'DisplayName', 'Solución analítica');
curva_pinn = plot(ejes_video, x_malla ./ 1000, C_pinn_malla(1, :), 'r--', 'LineWidth', 2, 'DisplayName', 'PINN');

ylim(ejes_video, [limite_inferior_C, limite_superior_C]);
xlim(ejes_video, [0, L/1000]);

xlabel(ejes_video, 'x (km)');
ylabel(ejes_video, 'C(x,t) (Bq/m^3)');
legend(ejes_video, 'Location', 'northwest');

video_evaluacion = VideoWriter(nombre_video_evaluacion, 'MPEG-4');
video_evaluacion.FrameRate = 20;
video_evaluacion.Quality = 90;
open(video_evaluacion);

for indice_tiempo = 1:length(t_malla)

    curva_analitica.YData = C_analitica_malla(indice_tiempo, :);
    curva_pinn.YData = C_pinn_malla(indice_tiempo, :);
    title(ejes_video, sprintf('Comparación PINN vs analítica, t = %.2f h', t_malla(indice_tiempo) / 3600));
    frame = getframe(figura_video);
    writeVideo(video_evaluacion, frame);
end

close(video_evaluacion);
close(figura_video);
fprintf('Vídeo de evaluación guardado en:\n%s\n', nombre_video_evaluacion);