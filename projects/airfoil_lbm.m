function airfoil_lbm()
% AIRFOIL_LBM  Interactive 2-D airfoil flow simulation with tracer particles.
%
% PHYSICS
%   Solves the (weakly compressible) Navier-Stokes equations with the
%   lattice Boltzmann method (D2Q9, BGK collision) plus a Smagorinsky
%   large-eddy turbulence model so it stays stable at high Reynolds number.
%   The airfoil is a no-slip wall (half-way bounce-back). Lift and drag come
%   from momentum exchange at the wall. Tracer particles are advected by the
%   computed velocity field.
%
% CONTROLS
%   Reynolds number  - log-scale slider (chord-based Re = U*c/nu)
%   Airflow velocity - m/s. With Re fixed, chord = Re*nu/U, so velocity
%                      sets the physical chord, time scale, lift and drag.
%   Angle of attack  - degrees
%   NACA code        - type any 4-digit (e.g. 2412, 0012, 4415) or
%                      5-digit 210/220/230/240/250 series (e.g. 23012)
%                      and press Enter.
%
% Run with:   >> airfoil_lbm
%
% NOTES / LIMITS
%   * 2-D, incompressible-regime flow (lattice Mach number 0.14).
%   * Resolution is modest (chord = 48 cells), so boundary layers are NOT
%     resolved at high Re; the LES model carries the physics there. Treat
%     forces at Re > ~1e4 as qualitative. Raise Nx, Ny, C for more accuracy
%     (and expect it to run slower).
%   * In incompressible flow the dynamics depend only on Re; velocity
%     rescales the dimensional quantities (chord, time, forces).

    %% ---- Physical constants (air, ~15 C, sea level)
    nuAir  = 1.46e-5;      % kinematic viscosity  [m^2/s]
    rhoAir = 1.225;        % density              [kg/m^3]
    aSound = 340.3;        % speed of sound       [m/s]

    %% ---- Numerical setup (lattice units)
    Nx = 320;  Ny = 128;  Nn = Nx*Ny;
    C    = 48;             % chord length in lattice cells
    Ulb  = 0.08;           % freestream speed in lattice units
    Cs   = 0.12;           % Smagorinsky constant
    xq   = 0.30*Nx;        % quarter-chord position
    yq   = Ny/2;
    nSub = 10;             % LBM steps per displayed frame
    nPart = 1500;          % tracer particles

    c   = [0 0; 1 0; 0 1; -1 0; 0 -1; 1 1; -1 1; -1 -1; 1 -1];
    w   = [4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36];
    opp = [1 4 5 2 3 8 9 6 7];

    feqIn = eqScalar(1, Ulb, 0);                 % 1x9 freestream equilibrium
    inl   = reshape(feqIn, 1, 1, 9);
    [Xg, Yg] = ndgrid(1:Nx, 1:Ny);
    xv = 1:Nx;  yv = 1:Ny;

    %% ---- State (shared with nested functions)
    Re = 20000;  U = 10;  aoa = 5;  code = '2412';
    tau0 = 0.6;
    f = [];  solid = false(Nx, Ny);
    idxL = cell(9,1);  idxS = [];
    poly = zeros(2,4);
    rhoV = ones(Nn,1);  uxV = zeros(Nn,1);  uyV = zeros(Nn,1);
    UXm = zeros(Nx,Ny); UYm = zeros(Nx,Ny); RHOm = ones(Nx,Ny);
    paused = false;  tphys = 0;  ClS = 0;  CdS = 0;
    tH = [];  ClH = [];  CdH = [];
    pxp = 1 + rand(nPart,1)*(Nx-2);
    pyp = 1 + rand(nPart,1)*(Ny-1);
    maxAge = round(1.3*Nx/(Ulb*nSub));
    age = floor(rand(nPart,1)*maxAge);
    viewMode = 1;

    %% ---- GUI
    bg = [0.12 0.12 0.14];
    fig = figure('Name','Airfoil LBM simulation','NumberTitle','off', ...
        'Position',[80 60 1100 720],'Color',bg);
    ax = axes('Parent',fig,'Units','pixels','Position',[50 300 1000 400]);
    img = imagesc(ax,[1 Nx],[1 Ny],zeros(Ny,Nx));
    set(ax,'YDir','normal','DataAspectRatio',[1 1 1],'XTick',[],'YTick',[]);
    xlim(ax,[1 Nx]);  ylim(ax,[1 Ny]);
    try, colormap(ax,turbo); catch, colormap(ax,jet); end %#ok<NOCOMMA>
    hold(ax,'on');
    hAf = patch(ax,'XData',[0 0 0],'YData',[0 0 0], ...
        'FaceColor',[0.1 0.1 0.1],'EdgeColor',[1 1 1],'LineWidth',1);
    hP  = plot(ax,pxp,pyp,'.','Color',[1 1 1],'MarkerSize',5);
    hold(ax,'off');

    axH = axes('Parent',fig,'Units','pixels','Position',[60 45 330 190], ...
        'Color',[0.18 0.18 0.2],'XColor','w','YColor','w','Box','on');
    hold(axH,'on');
    lCl = plot(axH,nan,nan,'c','LineWidth',1.2);
    lCd = plot(axH,nan,nan,'y','LineWidth',1.2);
    hold(axH,'off');
    xlabel(axH,'time [ms]'); ylabel(axH,'coefficient'); grid(axH,'on');
    try
        legend(axH,{'C_L','C_D'},'TextColor','w','Color','none','EdgeColor','none');
    catch
        legend(axH,{'C_L','C_D'});
    end

    lbl = @(txt,y) uicontrol(fig,'Style','text','String',txt,'Units','pixels', ...
        'Position',[420 y 140 20],'HorizontalAlignment','left', ...
        'BackgroundColor',bg,'ForegroundColor','w','FontSize',10);
    val = @(y) uicontrol(fig,'Style','text','String','','Units','pixels', ...
        'Position',[875 y 180 20],'HorizontalAlignment','left', ...
        'BackgroundColor',bg,'ForegroundColor',[0.5 0.9 1],'FontSize',10);

    lbl('Reynolds number',235);
    hRe = uicontrol(fig,'Style','slider','Min',2.7,'Max',5.5,'Value',log10(Re), ...
        'Units','pixels','Position',[565 237 300 18],'Callback',@(~,~)cbRe());
    tRe = val(235);

    lbl('Airflow velocity',200);
    hU = uicontrol(fig,'Style','slider','Min',1,'Max',100,'Value',U, ...
        'Units','pixels','Position',[565 202 300 18],'Callback',@(~,~)cbU());
    tU = val(200);

    lbl('Angle of attack',165);
    hA = uicontrol(fig,'Style','slider','Min',-15,'Max',20,'Value',aoa, ...
        'Units','pixels','Position',[565 167 300 18],'Callback',@(~,~)cbAoa());
    tA = val(165);

    lbl('NACA airfoil',130);
    hNaca = uicontrol(fig,'Style','edit','String',code,'Units','pixels', ...
        'Position',[565 131 100 22],'Callback',@(~,~)cbNaca());
    hMsg = uicontrol(fig,'Style','text','Units','pixels', ...
        'String','4-digit (2412) or 5-digit 210-250 series (23012), then Enter', ...
        'Position',[675 128 380 22],'HorizontalAlignment','left', ...
        'BackgroundColor',bg,'ForegroundColor',[0.7 0.7 0.7],'FontSize',9);

    lbl('Display',95);
    uicontrol(fig,'Style','popupmenu','Units','pixels', ...
        'String',{'Speed |u|/U','Vorticity','Pressure coeff. Cp'}, ...
        'Position',[565 97 160 22],'Callback',@(s,~)cbView(s));

    uicontrol(fig,'Style','pushbutton','String','Pause','Units','pixels', ...
        'Position',[565 58 90 28],'Callback',@(s,~)cbPause(s));
    uicontrol(fig,'Style','pushbutton','String','Reset flow','Units','pixels', ...
        'Position',[665 58 90 28],'Callback',@(~,~)cbReset());

    hInfo = uicontrol(fig,'Style','text','Units','pixels','String','', ...
        'Position',[420 8 640 42],'HorizontalAlignment','left', ...
        'BackgroundColor',bg,'ForegroundColor','w','FontSize',10);

    %% ---- Initialise
    cbRe();  cbU();  cbAoa();
    buildAirfoil();
    initFlow();

    %% ---- Main loop
    while ishandle(fig)
        if ~paused
            fxs = 0;  fys = 0;
            for k = 1:nSub
                [fxk, fyk] = step();
                fxs = fxs + fxk;  fys = fys + fyk;
            end
            if ~all(isfinite(rhoV(1:50:end)))   % numerical blow-up guard
                initFlow();  continue
            end
            q  = 0.5*Ulb^2;
            Cd = (fxs/nSub)/(q*C);
            Cl = (fys/nSub)/(q*C);
            ClS = 0.95*ClS + 0.05*Cl;  CdS = 0.95*CdS + 0.05*Cd;
            chordM = Re*nuAir/U;
            dt = (chordM/C)*Ulb/U;               % physical time per LBM step
            tphys = tphys + nSub*dt;
            tH(end+1) = tphys*1e3;  ClH(end+1) = Cl;  CdH(end+1) = Cd; %#ok<AGROW>
            if numel(tH) > 400
                tH = tH(end-399:end); ClH = ClH(end-399:end); CdH = CdH(end-399:end);
            end
            computeFields();
            advectParticles();
            render();
            set(lCl,'XData',tH,'YData',ClH);
            set(lCd,'XData',tH,'YData',CdH);
            qd = 0.5*rhoAir*U^2;
            set(hInfo,'String',sprintf(['NACA %s   alpha = %.1f deg   chord = %.3f m   ' ...
                'Re = %.3g   U = %.1f m/s (Mach %.3f)\n' ...
                'C_L = %.3f   C_D = %.4f   Lift = %.2f N/m   Drag = %.3f N/m   t = %.1f ms'], ...
                code, aoa, chordM, Re, U, U/aSound, ClS, CdS, ...
                ClS*qd*chordM, CdS*qd*chordM, tphys*1e3));
            drawnow;
        else
            drawnow;  pause(0.05);
        end
    end

    %% ======================= nested functions =======================

    function feq1 = eqScalar(r, ux0, uy0)
        cu0 = ux0*c(:,1)' + uy0*c(:,2)';
        feq1 = w.*r.*(1 + 3*cu0 + 4.5*cu0.^2 - 1.5*(ux0^2 + uy0^2));
    end

    function [fx, fy] = step()
        % --- macroscopic moments
        R    = reshape(f, Nn, 9);
        rhoV = sum(R, 2);
        uxV  = (R*c(:,1))./rhoV;
        uyV  = (R*c(:,2))./rhoV;
        % --- equilibrium
        cu   = uxV*c(:,1)' + uyV*c(:,2)';
        feq  = rhoV.*w.*(1 + 3*cu + 4.5*cu.^2 - 1.5*(uxV.^2 + uyV.^2));
        fneq = R - feq;
        % --- Smagorinsky local relaxation time
        Pxx = fneq*(c(:,1).^2);
        Pyy = fneq*(c(:,2).^2);
        Pxy = fneq*(c(:,1).*c(:,2));
        Pm  = sqrt(Pxx.^2 + Pyy.^2 + 2*Pxy.^2);
        tauT = 0.5*(tau0 + sqrt(tau0^2 + 18*sqrt(2)*Cs^2*Pm./rhoV));
        % --- collision
        fp = reshape(R - fneq./tauT, Nx, Ny, 9);
        % --- streaming
        fn = zeros(Nx, Ny, 9);
        for i = 1:9
            fn(:,:,i) = circshift(fp(:,:,i), [c(i,1) c(i,2)]);
        end
        % --- half-way bounce-back and momentum-exchange force
        fx = 0;  fy = 0;
        for i = 2:9
            ids = idxL{i};
            if isempty(ids), continue; end
            vv = fp(ids + (i-1)*Nn);
            fn(ids + (opp(i)-1)*Nn) = vv;
            s2 = 2*sum(vv);
            fx = fx + s2*c(i,1);
            fy = fy + s2*c(i,2);
        end
        % --- open boundaries: outflow (zero gradient), far-field freestream
        fn(Nx,:,:) = fn(Nx-1,:,:);
        fn(:,1,:)  = repmat(inl,[Nx 1 1]);
        fn(:,Ny,:) = repmat(inl,[Nx 1 1]);
        fn(1,:,:)  = repmat(inl,[1 Ny 1]);
        % --- keep solid nodes quiescent
        for i = 1:9
            fn(idxS + (i-1)*Nn) = w(i);
        end
        f = fn;
    end

    function computeFields()
        UXm = reshape(uxV, Nx, Ny);  UYm = reshape(uyV, Nx, Ny);
        RHOm = reshape(rhoV, Nx, Ny);
        UXm(idxS) = 0;  UYm(idxS) = 0;
    end

    function advectParticles()
        u = interp2(xv, yv, UXm', pxp, pyp, 'linear', 0);
        v = interp2(xv, yv, UYm', pxp, pyp, 'linear', 0);
        pxp = pxp + nSub*u;
        pyp = pyp + nSub*v;
        age = age + 1;
        ix = min(max(round(pxp),1),Nx);  iy = min(max(round(pyp),1),Ny);
        inSolid = solid(sub2ind([Nx Ny], ix, iy));
        bad = pxp > Nx-1 | pxp < 1 | pyp < 1 | pyp > Ny | inSolid | age > maxAge;
        nb = nnz(bad);
        pxp(bad) = 1 + rand(nb,1)*2;
        pyp(bad) = 1 + rand(nb,1)*(Ny-1);
        age(bad) = 0;
        set(hP,'XData',pxp,'YData',pyp);
    end

    function render()
        switch viewMode
            case 1
                fld = sqrt(UXm.^2 + UYm.^2)/Ulb;  cl = [0 1.8];
            case 2
                dvdx = (circshift(UYm,[-1 0]) - circshift(UYm,[1 0]))/2;
                dudy = (circshift(UXm,[0 -1]) - circshift(UXm,[0 1]))/2;
                fld = (dvdx - dudy)*C/Ulb;  cl = [-25 25];
            otherwise
                fld = (RHOm - 1)/3/(0.5*Ulb^2);  cl = [-3 1];
        end
        set(img,'CData',fld');
        set(ax,'CLim',cl);
    end

    function buildAirfoil()
        poly = naca_polygon(code, aoa, C, xq, yq);
        newSolid = reshape(inpolygon(Xg(:), Yg(:), poly(1,:), poly(2,:)), Nx, Ny);
        if ~isempty(f)
            freed = solid & ~newSolid;      % nodes that became fluid
            for i = 1:9
                tmp = f(:,:,i);  tmp(freed) = feqIn(i);  f(:,:,i) = tmp;
            end
        end
        solid = newSolid;
        idxS  = find(solid);
        for i = 2:9
            lk = ~solid & circshift(solid, [-c(i,1) -c(i,2)]);
            idxL{i} = find(lk);
        end
        set(hAf,'XData',poly(1,:),'YData',poly(2,:));
    end

    function initFlow()
        f = repmat(reshape(feqIn,1,1,9), [Nx Ny 1]);
        for i = 1:9
            f(idxS + (i-1)*Nn) = w(i);
        end
        tphys = 0;  ClS = 0;  CdS = 0;
        tH = [];  ClH = [];  CdH = [];
        rhoV = ones(Nn,1);  uxV = Ulb*ones(Nn,1);  uyV = zeros(Nn,1);
        computeFields();
    end

    %% ---- callbacks
    function cbRe()
        Re = 10^get(hRe,'Value');
        tau0 = 3*(Ulb*C/Re) + 0.5;
        set(tRe,'String',sprintf('%.3g',Re));
    end
    function cbU()
        U = get(hU,'Value');
        set(tU,'String',sprintf('%.1f m/s',U));
    end
    function cbAoa()
        aoa = get(hA,'Value');
        set(tA,'String',sprintf('%.1f deg',aoa));
        if ~isempty(f), buildAirfoil(); end
    end
    function cbNaca()
        newCode = strtrim(get(hNaca,'String'));
        try
            naca_polygon(newCode, 0, C, xq, yq);   % validate
            code = newCode;
            buildAirfoil();
            tH = [];  ClH = [];  CdH = [];
            set(hMsg,'String',['Loaded NACA ' code],'ForegroundColor',[0.7 0.7 0.7]);
        catch err
            set(hNaca,'String',code);
            set(hMsg,'String',err.message,'ForegroundColor',[1 0.6 0.3]);
        end
    end
    function cbView(src)
        viewMode = get(src,'Value');
    end
    function cbPause(src)
        paused = ~paused;
        if paused, set(src,'String','Resume'); else, set(src,'String','Pause'); end
    end
    function cbReset()
        initFlow();
    end
end

%% ======================= local functions =======================
function P = naca_polygon(code, alphaDeg, C, xc, yc)
% Returns a 2xM polygon (lattice coordinates) of a NACA 4- or 5-digit airfoil,
% rotated by alphaDeg (positive = nose up) about the quarter chord.
    code = strtrim(code);
    if isempty(code) || ~all(isstrprop(code,'digit'))
        error('NACA code must contain digits only.');
    end
    n = 120;
    beta = linspace(0, pi, n);
    x = (1 - cos(beta))/2;
    yc_ = zeros(size(x));  dyc = zeros(size(x));
    switch numel(code)
        case 4
            m = str2double(code(1))/100;
            p = str2double(code(2))/10;
            t = str2double(code(3:4))/100;
            if m > 0 && p > 0
                a = x < p;
                yc_(a)  = m/p^2*(2*p*x(a) - x(a).^2);
                dyc(a)  = 2*m/p^2*(p - x(a));
                yc_(~a) = m/(1-p)^2*((1 - 2*p) + 2*p*x(~a) - x(~a).^2);
                dyc(~a) = 2*m/(1-p)^2*(p - x(~a));
            end
        case 5
            ids = {'210','220','230','240','250'};
            rr  = [0.0580 0.1260 0.2025 0.2900 0.3910];
            kk  = [361.400 51.640 15.957 6.643 3.230];
            j = find(strcmp(code(1:3), ids), 1);
            if isempty(j)
                error('5-digit series supported: 210, 220, 230, 240, 250 (e.g. 23012).');
            end
            r = rr(j);  k1 = kk(j)*str2double(code(1))/2;
            t = str2double(code(4:5))/100;
            a = x < r;
            yc_(a)  = k1/6*(x(a).^3 - 3*r*x(a).^2 + r^2*(3 - r)*x(a));
            dyc(a)  = k1/6*(3*x(a).^2 - 6*r*x(a) + r^2*(3 - r));
            yc_(~a) = k1*r^3/6*(1 - x(~a));
            dyc(~a) = -k1*r^3/6;
        otherwise
            error('Enter a 4-digit or 5-digit NACA code.');
    end
    if t < 0.04 || t > 0.30
        error('Thickness must be between 4% and 30% of chord for this grid.');
    end
    yt = 5*t*(0.2969*sqrt(x) - 0.1260*x - 0.3516*x.^2 + 0.2843*x.^3 - 0.1036*x.^4);
    th = atan(dyc);
    xu = x - yt.*sin(th);  yu = yc_ + yt.*cos(th);
    xl = x + yt.*sin(th);  yl = yc_ - yt.*cos(th);
    X = [xu, fliplr(xl)];  Y = [yu, fliplr(yl)];
    X = X - 0.25;                                   % rotate about quarter chord
    ca = cosd(alphaDeg);  sa = sind(alphaDeg);
    Xr =  X*ca + Y*sa;
    Yr = -X*sa + Y*ca;
    P = [xc + C*Xr; yc + C*Yr];
end